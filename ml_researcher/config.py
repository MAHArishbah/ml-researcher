import contextlib
import json
import logging
import os
import sqlite3
import tempfile
from pathlib import Path

from dotenv import load_dotenv

if os.getenv("ML_RESEARCHER_NO_DOTENV") != "1":
    load_dotenv(Path(__file__).parent.parent / ".env")


_SAFE_SUBPROCESS_ENV_KEYS = (
    "PATH", "HOME", "USER", "LOGNAME", "TMPDIR", "TEMP", "TMP",
    "LANG", "LC_ALL", "LC_CTYPE", "TZ", "LD_LIBRARY_PATH",
    "VIRTUAL_ENV", "PYTHONPATH", "SYSTEMROOT", "WINDIR",
)


def minimal_subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Allow-listed environment for child processes (PDF/Office parsers, local git): passes runtime paths
    and locale without leaking `.env` API keys, tokens, or cloud credentials."""
    env = {k: os.environ[k] for k in _SAFE_SUBPROCESS_ENV_KEYS if k in os.environ}
    if extra:
        env.update(extra)
    return env


PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "")
LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "global")


def require_gcp_project() -> str:
    """GOOGLE_CLOUD_PROJECT on first Google Cloud call, so non-Google providers and offline tests import cleanly."""
    if PROJECT:
        return PROJECT
    if p := os.getenv("GOOGLE_CLOUD_PROJECT", ""):
        return p
    raise RuntimeError("GOOGLE_CLOUD_PROJECT is not set (add it to .env for Vertex AI / Cloud Logging)")

def _spec(value: str) -> str:
    """Models are "provider:model" (e.g. "anthropic:claude-sonnet-5-5"); a bare name means Gemini."""
    return value if ":" in value else f"google_genai:{value}"


MAIN_MODEL = _spec(os.getenv("MAIN_MODEL") or os.getenv("RESEARCH_MODEL", "gemini-3.8-flash"))   # router, planner,
RESEARCHER_MODEL = _spec(os.getenv("RESEARCHER_MODEL") or MAIN_MODEL)     # reviewer, synthesizer, answers | researchers
RESEARCHER_EFFORT = os.getenv("RESEARCHER_EFFORT", "low")   # researchers' thinking: minimal | low | medium | high
JUDGE_MODEL = _spec(os.getenv("JUDGE_MODEL") or MAIN_MODEL)               # evaluate: golden-set writer + DeepEval judge
VISION_MODEL = _spec(os.getenv("VISION_MODEL") or RESEARCHER_MODEL)       # image captions during ingest
WEB_SEARCH = os.getenv("WEB_SEARCH", "true").lower() == "true"          # allow /web questions (Gemini grounding)
CODE_DIRS = [Path(os.path.expanduser(p.strip())) for p in os.getenv("CODE_DIRS", "/mnt/e/AI_ML/Prac").split(",")
             if p.strip()]                                            # your code, indexed with ingest --code
# folders inside CODE_DIRS that are left out, by full path; default: this project's own scratch folder
CODE_SKIP_DIRS = [Path(os.path.expanduser(p.strip())) for p in os.getenv(
    "CODE_SKIP_DIRS", str(Path(__file__).resolve().parent.parent / "experiments")).split(",") if p.strip()]
CODE_SANDBOX = os.getenv("CODE_SANDBOX", "auto").lower()                  # auto (MAIN_MODEL's provider) | google_genai
                                                                          # | anthropic | none

VECTOR_BACKEND=os.getenv("VECTOR_BACKEND","chroma").lower()
DOCS_DIR = Path(os.getenv("LOCAL_DOCS_DIR", "/mnt/e/AI_ML"))
CHROMA_DIR = Path(os.path.expanduser(os.getenv("CHROMA_DIR", "~/.ml_researcher/chroma")))
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-2")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))
EMBED_BATCH = int(os.getenv("EMBED_BATCH", "64"))                        # chunks sent per embed_content call
EMBED_WORKERS = int(os.getenv("EMBED_WORKERS", "4"))
FILE_WORKERS = int(os.getenv("FILE_WORKERS", "2"))
PDF_MEMORY_MB = int(os.getenv("PDF_MEMORY_MB", "2048"))     # one PDF reader may use this much (0 = no limit)
HYBRID = os.getenv("HYBRID_SEARCH", "true").lower() == "true"
HNSW_EF_SEARCH = int(os.getenv("HNSW_EF_SEARCH", "100"))
# Retrieval upgrades (see README "Retrieval upgrades"):
CONTEXT_HEADERS = os.getenv("CONTEXT_HEADERS", "false").lower() == "true"   # embed chunks with a document summary
MULTI_QUERY = int(os.getenv("MULTI_QUERY", "0"))                         # extra rewordings per notes search (0 = off)
NEIGHBOR_HITS = int(os.getenv("NEIGHBOR_HITS", "2"))                     # top hits returned with the chunks around them
LLM_RPS = float(os.getenv("LLM_RPS") or os.getenv("GEMINI_RPS", "5"))  # max model calls/s per process; 0 = no limit
# Max silence (s) on a model connection before the call is abandoned and retried (same model, same prompt).
# Streaming answers that keep sending tokens never hit it; only a request that gets no reply does.
SUMMARY_TRIGGER_TOKENS = int(os.getenv("SUMMARY_TRIGGER_TOKENS", "30000"))  # follow-ups: summarise older turns
                                                                          # once the conversation is this long
REPLY_TIMEOUT = float(os.getenv("REPLY_TIMEOUT", "90"))          # answer + synthesizer
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "90"))            # captions, judge, article condensing, summaries
FAST_LLM_TIMEOUT = float(os.getenv("FAST_LLM_TIMEOUT", "45"))  # router, planner, reviewer, researchers (2-10 s)
SANDBOX_TIMEOUT = float(os.getenv("SANDBOX_TIMEOUT", "180"))   # Python checks: code runs before any reply comes back
MATH_CHECK = os.getenv("MATH_CHECK", "auto").lower()   # re-derive key results after a reply: auto | always | off
MATH_CHECK_MAX = int(os.getenv("MATH_CHECK_MAX", "12"))  # results re-derived per reply
BATCH_RPS = float(os.getenv("BATCH_RPS", "1"))       # stricter pace for batch jobs (ingest, evaluate)
RERANK = os.getenv("RERANK", "true").lower() == "true"            # needs COHERE_API_KEY
RERANK_MODEL = os.getenv("RERANK_MODEL", "rerank-v5.0-pro")
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "15"))     # fused hits sent to the reranker
COHERE_API_KEY = os.getenv("COHERE_API_KEY", "")
COHERE_RPM = float(os.getenv("COHERE_RPM", "9"))   # rerank calls per minute; a Trial key allows 10 (0 = no limit)
CHECKPOINT_DB = Path(os.path.expanduser(os.getenv("CHECKPOINT_DB", "~/.ml_researcher/checkpoints.sqlite")))

MEMORY_FILE = Path(os.path.expanduser(os.getenv("MEMORY_FILE", "~/.ml_researcher/memory.json")))  # profile facts
MEMORY_AUTO = os.getenv("MEMORY_AUTO", "true").lower() == "true"     # mine every finished turn for memories
MEMORY_TOP_K = int(os.getenv("MEMORY_TOP_K", "8"))                    # memories recalled per /memory turn
MEMORY_CANDIDATES = int(os.getenv("MEMORY_CANDIDATES", "200"))        # nearest memories scored per recall
MEMORY_DECAY = float(os.getenv("MEMORY_DECAY", "0.995"))              # recency = DECAY ** hours since last use
MEMORY_WEIGHTS = tuple(
    float(w) for w in os.getenv("MEMORY_WEIGHTS", "1,1,1").split(",")
)  # recency, importance, relevance
MEMORY_REFLECT_AT = int(os.getenv("MEMORY_REFLECT_AT", "150"))        # importance sum that triggers a reflection

LOG_DIR = Path(os.path.expanduser(os.getenv("LOG_DIR", "~/.ml_researcher/logs")))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_TO_GCP = os.getenv("LOG_TO_GCP", "false").lower() == "true"   # also ship logs to Cloud Logging
LOG_NAME = os.getenv("LOG_NAME", "ml-researcher")                  # Cloud Logging log name
LOG_PROMPTS = os.getenv("LOG_PROMPTS", "true").lower() == "true"    # include prompt text in request logs
DASHBOARD_TZ = os.getenv("DASHBOARD_TZ", "UTC")                    # times on the dashboard page, e.g. Asia/Kolkata


RAG_LOCATION = os.getenv("RAG_LOCATION", "europe-west4")
RAG_CORPUS_NAME = os.getenv("RAG_CORPUS_NAME", "ml-notes")


GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "")

# Questions about your own runs and commits (activity.py): off until these are set. Not WANDB_API_KEY / GITHUB_TOKEN,
# so that nothing else on this computer picks them up.
WANDB_READ_KEY = os.getenv("WANDB_READ_KEY", "").strip()
WANDB_ENTITY = os.getenv("WANDB_ENTITY", "").strip()                # user or team name; empty = the key's own
GITHUB_READ_TOKEN = os.getenv("GITHUB_READ_TOKEN", "").strip()

DATA_DIR = Path(os.path.expanduser("~/.ml_researcher"))

# named when the assistant is asked who made Residual
RESIDUAL_DEVELOPER = os.getenv("RESIDUAL_DEVELOPER", "Rishabh").strip() or "Rishabh"

# Local push-to-talk voice input (faster-whisper on CPU; opt-in, zero cloud STT, no implicit downloads)
STT_ENABLED = os.getenv("STT_ENABLED", "false").lower() == "true"
STT_MODEL = os.getenv("STT_MODEL", "base.en").strip() or "base.en"
STT_THREADS = max(1, int(os.getenv("STT_THREADS", "4")))
STT_MAX_SECONDS = float(os.getenv("STT_MAX_SECONDS", "120"))
STT_MODEL_DIR = Path(os.path.expanduser(os.getenv("STT_MODEL_DIR", "~/.ml_researcher/models/whisper")))

# Nightly Digest (scheduled ML papers + verified lab blogs shortlist)
DIGEST_ENABLED = os.getenv("DIGEST_ENABLED", "true").lower() == "true"
DIGEST_MAX_ITEMS = max(0, int(os.getenv("DIGEST_MAX_ITEMS", "12")))  # 0 = no limit

# AI illustrations (/imagine <description> in Researcher chat; off by default, explicit-only)
IMAGE_GEN = os.getenv("IMAGE_GEN", "false").lower() == "true"
IMAGE_MODEL = os.getenv("IMAGE_MODEL", "").strip()
IMAGE_DAILY_CAP = min(max(int(os.getenv("IMAGE_DAILY_CAP", "10")), 1), 50)
IMAGE_MAX_PROMPT_CHARS = max(1, int(os.getenv("IMAGE_MAX_PROMPT_CHARS", "1000")))
IMAGE_TIMEOUT = float(os.getenv("IMAGE_TIMEOUT", "180"))


def private_dir(path: Path) -> Path:
    """Create `path` (and parents). Folders in the app's own DATA_DIR are made owner-only: conversations and logs
    hold your questions, and files inside a 700 folder are protected whatever their own mode. A folder set
    elsewhere in .env is created but its permissions are left alone."""
    path.mkdir(parents=True, exist_ok=True)
    if path == DATA_DIR or DATA_DIR in path.parents:
        with contextlib.suppress(OSError):               # e.g. a folder on a Windows drive: leave it
            path.chmod(0o700)
    return path


def read_json(path: Path) -> dict:
    """Read a JSON dict file, returning {} if missing, unreadable or corrupt (never crashes startup)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError) as e:
        logging.getLogger("ml_researcher.config").warning("ignoring unreadable JSON %s: %s", path.name, e)
        return {}


def write_json(path: Path, data: dict, indent: int | None = None) -> None:
    """Atomically write `data` to `path` via a sibling temp file + os.replace, so concurrent readers never
    see a half-written JSON file."""
    private_dir(path.parent)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
                                         delete=False, encoding="utf-8") as f:
            tmp = Path(f.name)
            json.dump(data, f, indent=indent, ensure_ascii=False)
        os.replace(tmp, path)
    except BaseException:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
        raise


# Single-user UI authentication (optional on localhost unless set; mandatory if bound beyond localhost)
APP_PASSWORD_HASH = os.getenv("APP_PASSWORD_HASH", "").strip()
AUTH_MAX_ATTEMPTS = max(1, int(os.getenv("AUTH_MAX_ATTEMPTS", "5")))
AUTH_LOCKOUT_SECONDS = max(10, int(os.getenv("AUTH_LOCKOUT_SECONDS", "300")))

SQLITE_TIMEOUT_S = 30.0          # wait up to 30 s for another process's write instead of "database is locked"


def concurrent_pragmas(conn: sqlite3.Connection) -> sqlite3.Connection:
    """WAL + a 30 s busy timeout. The UI, the terminal chat and detached agent workers write the same SQLite files
    (checkpoints, study, jobs) from separate processes: WAL lets readers run during a write, and the timeout makes
    an overlapping writer wait its turn. WAL needs a local filesystem; if it can't be enabled the default stays."""
    with contextlib.suppress(sqlite3.OperationalError):
        conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(f"PRAGMA busy_timeout = {int(SQLITE_TIMEOUT_S * 1000)}")
    return conn
