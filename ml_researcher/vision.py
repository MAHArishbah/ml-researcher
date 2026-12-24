import base64
import hashlib
import io
import threading
from pathlib import Path

from langchain_core.messages import HumanMessage
from PIL import Image, ImageOps

from .config import DATA_DIR, VISION_MODEL, private_dir, read_json, write_json
from .llm import text_of
from .prompts import prompt

_cache_lock = threading.Lock()
CACHE = Path.home() / ".ml_researcher" / "captions.json"
_cache: dict[str, str] | None = None          # captions.json (13 MB), read when the first image needs it


def _captions() -> dict:
    """The caption cache (caller holds _cache_lock)."""
    global _cache
    if _cache is None:
        _cache = read_json(CACHE)
    return _cache


_OK_MIME={"image/png","image/jpeg","image/webp"}
MIN_PX=120  # skip icons/bullets smaller than this on either side

OCR=prompt("VISION_OCR")

def prepare(blob:bytes,mime:str)->tuple[bytes,str]|None:
    """Return (bytes, mime) Gemini accepts, or None for tiny/unsupported images (e.g. EMF/WMF)."""
    try:
        im=Image.open(io.BytesIO(blob))
    except Exception:
        return None
    if min(im.size)<MIN_PX:
        return None
    if mime in _OK_MIME:
        return blob,mime
    buf=io.BytesIO()
    try:
        im.convert("RGB").save(buf,"PNG")
    except Exception:            # e.g. WMF/EMF: Pillow opens the header but can't decode it on Linux
        return None
    return buf.getvalue(),"image/png"

_llm=None

def _vision_llm():
    """Any multimodal chat model (VISION_MODEL); created on first use so imports stay cheap.
    Retries and the shared rate limit come from llm.chat_model."""
    global _llm
    if _llm is None:
        from .llm import chat_model
        _llm=chat_model(VISION_MODEL)
    return _llm

def caption(img:bytes,mime:str,ctx:str="",ocr:bool=False)->str:
    key=hashlib.sha256(img).hexdigest()+(":ocr" if ocr else "")   # provider-independent: cache survives a switch
    with _cache_lock:
        if key in _captions():
            return _captions()[key]
    instruction=OCR if ocr else prompt("VISION_DESCRIBE",ctx=ctx[:1500])
    msg=HumanMessage(content=[{"type":"image","base64":base64.b64encode(img).decode(),"mime_type":mime},
                              {"type":"text","text":instruction}])
    text=text_of(_vision_llm().invoke([msg])).strip()
    text="" if text=="SKIP" else text
    with _cache_lock:
        _captions()[key]=text
        write_json(CACHE, _captions())
    return text


# ---------- images attached to a chat question ----------
try:                                       # iPhone photos (HEIC/HEIF); optional dependency
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIC_OK = True
except ImportError:
    HEIC_OK = False

UPLOAD_TYPES = ["png", "jpg", "jpeg", "webp", "gif", "bmp"] + (["heic", "heif"] if HEIC_OK else [])
UPLOADS = DATA_DIR / "uploads"
MAX_SIDE = 2048          # phone photos are ~4000 px; this keeps text readable and uploads small


def save_upload(blob: bytes) -> Path:
    """Save an image attached to a question, from any device: phone photos are turned upright (EXIF orientation),
    HEIC/WebP/... are re-encoded as JPEG (or PNG when transparent) and shrunk to MAX_SIDE.
    Returns its path; raises ValueError if it isn't a readable image."""
    try:
        im = Image.open(io.BytesIO(blob))
        im = ImageOps.exif_transpose(im)        # also loads the pixels
    except Exception as e:
        raise ValueError(f"not a readable image ({type(e).__name__})") from e
    im.thumbnail((MAX_SIDE, MAX_SIDE))          # only ever shrinks, keeps the aspect ratio
    clear = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
    buf = io.BytesIO()
    if clear:
        im.save(buf, "PNG")
    else:
        im.convert("RGB").save(buf, "JPEG", quality=90)
    data = buf.getvalue()
    path = private_dir(UPLOADS) / f"{hashlib.sha256(data).hexdigest()[:24]}.{'png' if clear else 'jpg'}"
    if not path.exists():
        path.write_bytes(data)
    return path


def image_block(path: str | Path) -> dict:
    """A saved upload as a LangChain image content block (works for Gemini and Claude)."""
    mime = "image/png" if str(path).endswith(".png") else "image/jpeg"
    return {"type": "image", "base64": base64.b64encode(Path(path).read_bytes()).decode(), "mime_type": mime}


CHAT_KEY = ":chat"        # captions.json key suffix for attached-image transcripts (ingest uses "" and ":ocr")


def _upload_key(img: bytes) -> str:
    return hashlib.sha256(img).hexdigest()


def describe_image(path: str | Path) -> str:
    """Complete transcript of an attached image. It doesn't depend on the question, so each image goes to the
    vision model once: any later question about the same image (in any conversation) reuses the cached text."""
    img = Path(path).read_bytes()
    key = _upload_key(img) + CHAT_KEY
    with _cache_lock:
        if key in _captions():
            return _captions()[key]
    msg = HumanMessage(content=[image_block(path), {"type": "text", "text": prompt("VISION_QUESTION")}])
    text = text_of(_vision_llm().invoke([msg])).strip()
    with _cache_lock:
        _captions()[key] = text
        write_json(CACHE, _captions())
    return text


def _in_uploads(path: str | Path) -> Path | None:
    """The resolved path if it is a file inside UPLOADS, else None: paths read back from the conversation
    database are never trusted to point anywhere else."""
    p = Path(path).resolve()
    root = UPLOADS.resolve()
    return p if p.parent == root and p.is_file() else None


def delete_uploads(paths) -> int:
    """Delete attached images and their cached transcripts (also the older per-question ":q:" entries).
    Only files inside UPLOADS are touched. Returns how many files were deleted."""
    gone, shas = 0, set()
    for path in paths:
        if (p := _in_uploads(path)) is None:
            continue
        shas.add(_upload_key(p.read_bytes()))
        p.unlink(missing_ok=True)
        gone += 1
    if shas:
        with _cache_lock:
            stale = [k for k in _captions()
                     if (k.endswith(CHAT_KEY) or ":q:" in k) and k.split(":", 1)[0] in shas]
            for k in stale:
                del _captions()[k]
            if stale:
                write_json(CACHE, _captions())
    return gone


def all_uploads() -> list[Path]:
    return sorted(UPLOADS.glob("*")) if UPLOADS.exists() else []
