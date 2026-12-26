"""Kernel-isolated execution sandbox & AST sanity check for Nightly Architecture Lab experiments.

Security architecture:
  - **Linux Bubblewrap (`bwrap --unshare-all --new-session --die-with-parent --clearenv`) is the real
    security boundary**: zero network (`--unshare-all`), no host `/home` or `/mnt` or credentials, read-only
    `/work`, bounded `/tmp` tmpfs (`--size 256M`), optional cgroup process cap (`systemd-run --user --scope
    -p TasksMax=64`), hard wall-clock timeout, and `RLIMIT_AS` + `RLIMIT_FSIZE` inside the harness.
  - **Immutable harness & pinned dataset**: before every run, both the target's `train.py` harness and
    (for training runs) dataset file are verified against their SHA-256 hashes in `lab_target.toml`.
  - **Host-side output read (`_read_sandbox_metrics`)** opens `/out/{smoke,metrics}.json` with
    `O_RDONLY | O_NOFOLLOW`, verifies a regular file <= 1 MB via `fstat`, and strips all keys outside the
    strict numeric/status schema so a malicious symlink inside `/out` can never exfiltrate host files.
  - **Static AST check (`validate_model_code`)** is an early sanity check / speed bump (catches obvious
    mistakes and forbidden calls fast before spawning a sandbox), NOT relied upon as a standalone security wall.
"""
from __future__ import annotations

import ast
import functools
import hashlib
import json
import math
import os
import shutil
import signal
import stat
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from . import lab_targets
from .config import DATA_DIR

LAB_VENV = Path(os.path.expanduser(os.getenv("LAB_VENV", str(DATA_DIR / "lab_venv"))))
BASELINE_DIR = lab_targets.TARGETS_DIR / lab_targets.DEFAULT_TARGET_ID
MAX_MODEL_CHARS = 45_000
MAX_OUT_BYTES = 1_048_576            # 1 MB cap when reading /out/*.json on the host
TMPFS_MAX_BYTES = 256 * 1024 * 1024  # 256 MiB cap on /tmp inside bwrap
TASKS_MAX = 64                       # cgroup task cap when user systemd scope is available


_FORBIDDEN_VENV_DIRS = frozenset({
    Path("/"),
    Path("/bin"),
    Path("/etc"),
    Path("/lib"),
    Path("/lib64"),
    Path("/opt"),
    Path("/sbin"),
    Path("/tmp"),
    Path("/usr"),
    Path("/var"),
})


def allowed_data_roots(target: lab_targets.LabTarget | None = None) -> tuple[Path, ...]:
    """Directories permitted to hold Nightly Lab datasets mounted read-only into bwrap.

    Defaults strictly to `~/.ml_researcher/{lab_data,lab_repo/data,lab_repos}` plus `LAB_REPO_DIR`-derived
    repo data dirs (and `target.default_repo_dir / 'data'` when `target` is given). Users can opt in extra
    directories via `LAB_ALLOWED_DATA_DIRS` (pathsep-separated)."""
    roots = [
        (DATA_DIR / "lab_data").resolve(),
        (DATA_DIR / "lab_repo" / "data").resolve(),
        (DATA_DIR / "lab_repos").resolve(),
    ]
    env_repo = os.getenv("LAB_REPO_DIR", "").strip()
    if env_repo:
        base_repo = Path(os.path.expanduser(env_repo)).resolve()
        roots.append((base_repo / "data").resolve())
        roots.append((base_repo.parent / "lab_repos").resolve())
    if target is not None:
        roots.append((target.default_repo_dir / "data").resolve())
    extra = os.getenv("LAB_ALLOWED_DATA_DIRS", "").strip()
    for raw in extra.split(os.pathsep):
        if raw.strip():
            roots.append(Path(os.path.expanduser(raw.strip())).resolve())
    return tuple(dict.fromkeys(roots))


def validate_venv_path(venv_path: Path | str) -> Path:
    """Ensure a sandbox venv can never mount `/`, `/usr`, `$HOME`, or `~/.ml_researcher` into `/venv`.

    - Default `LAB_VENV` requires `bin/python` (supports `venv`, `uv`, and `conda create -p` without `pyvenv.cfg`).
    - Custom per-target venvs must live strictly inside `~/.ml_researcher/` (`DATA_DIR`) and carry either
      `pyvenv.cfg` (`venv`/`virtualenv`/`uv`) or `conda-meta/` (`conda create -p`), plus `bin/python`."""
    if not str(venv_path).strip():
        raise SandboxError("Venv path cannot be empty.")
    venv = Path(os.path.expanduser(str(venv_path))).resolve()
    home = Path.home().resolve()
    data_root = DATA_DIR.resolve()
    default_venv = LAB_VENV.resolve()

    if (
        venv in _FORBIDDEN_VENV_DIRS
        or Path("/usr").is_relative_to(venv)
        or home == venv
        or home.is_relative_to(venv)
        or data_root == venv
        or data_root.is_relative_to(venv)
    ):
        raise SandboxError(f"Refused unsafe venv path '{venv}': cannot mount root, system dirs, home, or DATA_DIR.")

    in_data_dir = venv.is_relative_to(data_root) and venv != data_root
    is_default = venv == default_venv
    if not (in_data_dir or is_default):
        raise SandboxError(
            f"Refused venv path '{venv}': custom venvs must live inside '{data_root}' "
            "(e.g. ~/.ml_researcher/lab_venv_*)."
        )

    if not is_default and not ((venv / "pyvenv.cfg").is_file() or (venv / "conda-meta").is_dir()):
        raise SandboxError(
            f"Refused venv path '{venv}': missing pyvenv.cfg or conda-meta/ (not a Python virtual/conda environment)."
        )
    if not (venv / "bin" / "python").is_file():
        raise SandboxError(f"minimal PyTorch venv missing python at {venv / 'bin' / 'python'}")
    return venv


def _target_configured_data_files(target: lab_targets.LabTarget | None) -> tuple[Path, ...]:
    """Resolved dataset files explicitly configured by a built-in/approved target's manifest or `data_env`."""
    if target is None:
        return ()
    files: list[Path] = []
    if target.data.strip():
        files.append(Path(os.path.expanduser(target.data.strip())).resolve())
    if target.data_env.strip():
        env_val = os.getenv(target.data_env.strip(), "").strip()
        if env_val:
            files.append(Path(os.path.expanduser(env_val)).resolve())
    return tuple(dict.fromkeys(files))


def _has_hidden_component(path: Path) -> bool:
    """True if any path component is hidden (excluding `.ml_researcher` inside `$HOME` / `DATA_DIR`)."""
    data_root = DATA_DIR.resolve()
    if path.is_relative_to(data_root):
        return any(part.startswith(".") for part in path.relative_to(data_root).parts)
    return any(part.startswith(".") for part in path.parts)


def validate_dataset_path(
    data_path: Path | str,
    roots: tuple[Path, ...] | None = None,
    target: lab_targets.LabTarget | None = None,
) -> Path:
    """Ensure a dataset file lives under an allowed data directory (or matches an already-approved target's
    configured `data` / `data_env` file) with no hidden files or hidden folder components
    (blocks `.ssh`, `.config`, `.env`, credentials, etc.)."""
    if not str(data_path).strip():
        raise SandboxError("Dataset path cannot be empty.")
    raw = Path(os.path.expanduser(str(data_path)))
    resolved = raw.resolve()
    if not resolved.is_file():
        raise SandboxError(f"Dataset file not found: {resolved}")

    perm_roots = roots if roots is not None else allowed_data_roots(target=target)
    matched_root: Path | None = None
    for r in perm_roots:
        if resolved.is_relative_to(r):
            matched_root = r
            break

    # For an already-approved/built-in target, also permit its exact configured manifest `data` or `data_env` file
    # (including symlinks from lab_data -> external storage), as long as the resolved path has no hidden components.
    if matched_root is None and target is not None:
        configured = _target_configured_data_files(target)
        if resolved in configured:
            if raw.name.startswith(".") or _has_hidden_component(resolved):
                raise SandboxError(
                    f"Refused hidden dataset path '{resolved}': hidden files and folders are not allowed."
                )
            return resolved

    if matched_root is None:
        shown = ", ".join(str(r) for r in perm_roots[:3])
        raise SandboxError(
            f"Refused dataset path '{resolved}': must be inside an allowed data folder ({shown}) "
            "or listed in LAB_ALLOWED_DATA_DIRS."
        )

    # Reject any hidden file or hidden directory below the allowed root (e.g. .env, .ssh, .config, .git)
    rel_parts = resolved.relative_to(matched_root).parts
    raw_rel_parts: tuple[str, ...] = ()
    for r in perm_roots:
        if raw.is_relative_to(r):
            raw_rel_parts = raw.relative_to(r).parts
            break
    if any(part.startswith(".") for part in (*rel_parts, *raw_rel_parts)) or raw.name.startswith("."):
        raise SandboxError(f"Refused hidden dataset path '{resolved}': hidden files and folders are not allowed.")
    return resolved

ALLOWED_IMPORTS = frozenset({
    "__future__",
    "collections",
    "dataclasses",
    "functools",
    "itertools",
    "math",
    "numbers",
    "torch",
    "torch.nn",
    "torch.nn.functional",
    "torch.utils.checkpoint",
    "typing",
})

FORBIDDEN_CALLS = frozenset({
    "__import__",
    "breakpoint",
    "compile",
    "delattr",
    "eval",
    "exec",
    "getattr",
    "globals",
    "input",
    "locals",
    "open",
    "setattr",
    "vars",
})

FORBIDDEN_NAMES = FORBIDDEN_CALLS | frozenset({
    "__builtins__",
    "__loader__",
    "__spec__",
    "__build_class__",
})

ALLOWED_DUNDER_ATTRS = frozenset({
    "__init__",
    "__call__",
    "__len__",
    "__getitem__",
    "__repr__",
    "__post_init__",
    "__enter__",
    "__exit__",
})

FORBIDDEN_ATTRS = frozenset({
    "_C",
    "ag_frame",
    "attrgetter",
    "builtins",
    "cell_contents",
    "cpp_extension",
    "cr_frame",
    "ctypes",
    "execv",
    "execve",
    "f_back",
    "f_builtins",
    "f_globals",
    "f_locals",
    "fork",
    "from_file",
    "gi_frame",
    "hub",
    "importlib",
    "jit",
    "link",
    "load",
    "methodcaller",
    "multiprocessing",
    "numpy",
    "onnx",
    "ops",
    "os",
    "pathlib",
    "popen",
    "save",
    "serialization",
    "shutil",
    "signal",
    "socket",
    "subprocess",
    "symlink",
    "sys",
    "system",
    "tb_frame",
    "tofile",
})

_COMMON_INT_KEYS = frozenset({"n_params", "steps", "target_steps", "seed", "vocab_size", "total_tokens", "num_classes"})
_COMMON_FLOAT_KEYS = frozenset({
    "wall_s", "tokens_per_sec", "samples_per_sec", "final_train_loss", "final_val_loss",
    "best_val_loss", "final_bpb", "final_val_acc", "best_val_acc", "peak_rss_mb",
})
_CURVE_FLOAT_KEYS = ("train_loss", "val_loss", "val_acc", "elapsed_s")


class SandboxError(RuntimeError):
    """Raised when sandbox prerequisites are missing or code/hashes fail static/runtime checks."""


@dataclass
class SandboxResult:
    ok: bool
    metrics: dict
    stdout: str
    stderr: str
    returncode: int


def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _import_allowed(mod: str) -> bool:
    if not mod:
        return False
    if mod in ALLOWED_IMPORTS:
        return True
    return mod.startswith(("torch.nn.", "typing."))


def validate_model_code(
    source: str,
    required_classes: tuple[str, ...] = ("GPTConfig", "GPT"),
) -> list[str]:
    """Static AST sanity and contract check for LLM-generated `model.py`. Returns list of violation messages."""
    errors: list[str] = []
    if not source or not source.strip():
        return ["model.py is empty"]
    if len(source) > MAX_MODEL_CHARS:
        return [f"model.py exceeds {MAX_MODEL_CHARS:,} characters"]
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return [f"SyntaxError at line {e.lineno}: {e.msg}"]

    defined_classes: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            defined_classes.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if not _import_allowed(alias.name):
                    errors.append(f"forbidden import '{alias.name}' (line {node.lineno})")
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                errors.append(f"relative import not allowed (line {node.lineno})")
            elif not _import_allowed(node.module or ""):
                errors.append(f"forbidden import from '{node.module}' (line {node.lineno})")
            else:
                for alias in node.names:
                    if alias.name == "*":
                        errors.append(f"wildcard import not allowed (line {node.lineno})")
                        continue
                    full = f"{node.module}.{alias.name}"
                    if alias.name in FORBIDDEN_ATTRS or (
                        alias.name.startswith("__") and alias.name.endswith("__")
                        and alias.name not in ALLOWED_DUNDER_ATTRS
                    ) or (
                        node.module == "torch" and alias.name in ("load", "save", "hub", "jit", "serialization")
                    ):
                        errors.append(f"forbidden imported symbol '{full}' (line {node.lineno})")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                errors.append(f"forbidden builtin call '{node.func.id}()' (line {node.lineno})")
        elif isinstance(node, ast.Attribute):
            is_bad_dunder = (
                node.attr.startswith("__") and node.attr.endswith("__")
                and node.attr not in ALLOWED_DUNDER_ATTRS
            )
            if node.attr in FORBIDDEN_ATTRS or is_bad_dunder:
                errors.append(f"forbidden attribute access '.{node.attr}' (line {node.lineno})")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            errors.append(f"forbidden name '{node.id}' (line {node.lineno})")

    for cls_name in required_classes:
        if cls_name not in defined_classes:
            errors.append(f"missing required class '{cls_name}'")
    return errors


def bwrap_path() -> str | None:
    return shutil.which("bwrap")


@functools.lru_cache(maxsize=1)
def _systemd_scope_available() -> bool:
    """True when `systemd-run --user --scope -p TasksMax=...` works on this host (caps fork bombs)."""
    sr = shutil.which("systemd-run")
    if not sr:
        return False
    try:
        p = subprocess.run(
            [sr, "--user", "--scope", "-q", "-p", f"TasksMax={TASKS_MAX}", "--", "true"],
            capture_output=True,
            timeout=5,
            check=False,
        )
        return p.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def sandbox_ready(target: lab_targets.LabTarget | None = None) -> tuple[bool, str]:
    """Check whether bubblewrap and the target's minimal PyTorch venv are available and valid."""
    bw = bwrap_path()
    if not bw:
        return False, "bubblewrap (bwrap) is not installed (sudo apt install bubblewrap)"
    venv = target.resolve_venv(LAB_VENV) if target is not None else LAB_VENV
    try:
        valid_venv = validate_venv_path(venv)
    except SandboxError as e:
        return False, str(e)
    tasks = f", TasksMax={TASKS_MAX}" if _systemd_scope_available() else ""
    return True, f"bwrap={bw}, venv={valid_venv}{tasks}"


def _build_bwrap_cmd(
    work_dir: Path,
    out_dir: Path,
    train_args: list[str],
    venv_dir: Path | None = None,
    use_systemd_scope: bool = True,
    data_ro_bind: tuple[Path, str] | None = None,
    max_mem_mb: int = 3072,
) -> list[str]:
    bw = bwrap_path()
    if not bw:
        raise SandboxError("bubblewrap (bwrap) is required to run AI-generated code safely (fail-closed).")
    venv = validate_venv_path(venv_dir or LAB_VENV)

    prefix: list[str] = []
    if use_systemd_scope and _systemd_scope_available():
        sr = shutil.which("systemd-run")
        if sr:
            prefix = [
                sr, "--user", "--scope", "-q",
                "-p", f"TasksMax={TASKS_MAX}",
                "-p", f"MemoryMax={int(max_mem_mb)}M",
                "--",
            ]

    cmd = [
        *prefix,
        bw,
        "--unshare-all",              # isolates network, PID, IPC, UTS, user namespaces (ZERO network access)
        "--new-session",              # detaches from controlling terminal (blocks TIOCSTI escape)
        "--die-with-parent",          # never leave orphan training processes behind
        "--clearenv",                 # strips ALL host env vars (.env, GCP creds, API keys, HOME)
        "--ro-bind", "/usr", "/usr",
        "--ro-bind", "/lib", "/lib",
    ]
    if Path("/lib64").exists():
        cmd += ["--ro-bind", "/lib64", "/lib64"]
    if Path("/etc/alternatives").exists():
        cmd += ["--ro-bind", "/etc/alternatives", "/etc/alternatives"]
    cmd += [
        "--ro-bind", str(venv), "/venv",
        "--ro-bind", str(work_dir.resolve()), "/work",
    ]
    if data_ro_bind is not None:
        host_data, mount_name = data_ro_bind
        cmd += ["--ro-bind", str(host_data.resolve()), f"/work/data/{mount_name}"]
    cmd += [
        "--bind", str(out_dir.resolve()), "/out",
        "--proc", "/proc",
        "--dev", "/dev",
        "--size", str(TMPFS_MAX_BYTES),
        "--tmpfs", "/tmp",
        "--chdir", "/work",
        "--setenv", "PATH", "/venv/bin:/usr/bin:/bin",
        "--setenv", "HOME", "/tmp",
        "--setenv", "OMP_NUM_THREADS", "4",
        "--setenv", "MKL_NUM_THREADS", "4",
        "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
        "/venv/bin/python", "/work/train.py",
        *train_args,
    ]
    return cmd


def _num_int(val) -> int | None:
    return int(val) if isinstance(val, int) and not isinstance(val, bool) else None


def _num_float(val) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        return f if math.isfinite(f) else None
    return None


def _sanitize_metrics(raw: object, mode: str, target: lab_targets.LabTarget | None = None) -> dict:
    """Keep ONLY the expected typed keys from sandbox JSON; drop all arbitrary/untrusted fields."""
    if not isinstance(raw, dict):
        return {"ok": False, "error": "sandbox output must be a JSON object"}

    out: dict = {"ok": bool(raw.get("ok") is True)}
    status = raw.get("status")
    if isinstance(status, str) and status in ("ok", "error", "diverged", "timeout"):
        out["status"] = status
    err = raw.get("error")
    if isinstance(err, str) and err.strip():
        out["error"] = err.strip()[:500]

    if mode == "smoke":
        for k in ("n_params", "grads_checked"):
            if (v := _num_int(raw.get(k))) is not None:
                out[k] = v
        for k in ("causality_max_diff", "init_loss"):
            if (v := _num_float(raw.get(k))) is not None:
                out[k] = v
        return out

    extra_allowed = set(target.allowed_metric_keys) if target is not None else set()
    if target is not None:
        extra_allowed.add(target.metric_key)
        extra_allowed.add(target.throughput_key)
    allowed_ints = _COMMON_INT_KEYS | (extra_allowed & _COMMON_INT_KEYS)
    allowed_floats = _COMMON_FLOAT_KEYS | (extra_allowed - allowed_ints)

    for k in allowed_ints:
        if (v := _num_int(raw.get(k))) is not None:
            out[k] = v
    for k in allowed_floats:
        if (v := _num_float(raw.get(k))) is not None:
            out[k] = v
    raw_curve = raw.get("curve")
    if isinstance(raw_curve, list):
        clean_curve: list[dict] = []
        for pt in raw_curve[:250]:
            if not isinstance(pt, dict):
                continue
            step = _num_int(pt.get("step"))
            if step is None:
                continue
            entry: dict = {"step": step}
            for ck in _CURVE_FLOAT_KEYS:
                if (cv := _num_float(pt.get(ck))) is not None:
                    entry[ck] = cv
            clean_curve.append(entry)
        out["curve"] = clean_curve
    return out


def _read_sandbox_metrics(
    out_file: Path,
    mode: str,
    target: lab_targets.LabTarget | None = None,
) -> dict:
    """Safely read `/out/{smoke,metrics}.json` on the host without following symlinks, enforcing a 1 MB regular-file
    limit and stripping every unexpected JSON key."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(out_file), flags)
    except FileNotFoundError:
        return {}
    except OSError as e:
        return {"ok": False, "error": f"refused unsafe sandbox output file ({e.strerror or type(e).__name__})"}

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return {"ok": False, "error": "refused non-regular sandbox output file"}
        if st.st_size > MAX_OUT_BYTES:
            return {"ok": False, "error": f"sandbox output exceeds {MAX_OUT_BYTES} byte limit"}
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_OUT_BYTES:
                return {"ok": False, "error": f"sandbox output exceeds {MAX_OUT_BYTES} byte limit"}
            chunks.append(chunk)
    finally:
        os.close(fd)

    try:
        parsed = json.loads(b"".join(chunks).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {"ok": False, "error": "corrupt metrics JSON"}
    return _sanitize_metrics(parsed, mode, target=target)


def verify_target_hashes(
    target: lab_targets.LabTarget,
    data_path: Path | None = None,
    check_data: bool = True,
) -> bytes:
    """Verify the target's immutable harness SHA-256 (and dataset SHA-256 when `check_data=True`).
    Returns the verified harness bytes; raises `SandboxError` on any mismatch."""
    harness_bytes = target.harness_path.read_bytes()
    actual_h = sha256_bytes(harness_bytes)
    if actual_h != target.harness_sha256:
        raise SandboxError(
            f"Harness SHA-256 mismatch for target '{target.id}': "
            f"expected {target.harness_sha256[:12]}..., got {actual_h[:12]}..."
        )
    if check_data:
        if data_path is None or not Path(data_path).is_file():
            raise SandboxError(f"Dataset not found for target '{target.id}': {data_path}")
        actual_d = sha256_file(Path(data_path))
        if actual_d != target.data_sha256:
            raise SandboxError(
                f"Dataset SHA-256 mismatch for target '{target.id}' ({data_path}): "
                f"expected {target.data_sha256[:12]}..., got {actual_d[:12]}..."
            )
    return harness_bytes


def run_in_sandbox(
    model_source: str,
    data_path: Path | None = None,
    mode: str = "smoke",
    steps: int | None = None,
    eval_interval: int | None = None,
    batch_size: int | None = None,
    block_size: int | None = None,
    seed: int = 1337,
    timeout_s: int = 600,
    max_mem_mb: int = 3500,
    threads: int = 4,
    venv_dir: Path | None = None,
    target: lab_targets.LabTarget | None = None,
    verify_data_hash: bool = True,
) -> SandboxResult:
    """Validate `model_source` via AST, verify harness & dataset SHA-256, and run inside bwrap with zero network."""
    tgt = target or lab_targets.load_target()
    violations = validate_model_code(model_source, required_classes=tgt.required_classes)
    if violations:
        err = "Static security/contract check failed: " + "; ".join(violations[:6])
        return SandboxResult(ok=False, metrics={"ok": False, "error": err}, stdout="", stderr=err, returncode=2)

    check_data = mode == "train" and verify_data_hash
    if mode == "train" and (data_path is None or not Path(data_path).is_file()):
        raise SandboxError(f"dataset not found: {data_path}")
    if check_data and data_path is not None:
        validate_dataset_path(data_path, target=tgt)
    train_src = verify_target_hashes(tgt, data_path=data_path, check_data=check_data)

    eff_steps = steps if steps is not None else tgt.default_steps
    eff_eval = eval_interval if eval_interval is not None else tgt.default_eval_interval
    eff_batch = batch_size if batch_size is not None else tgt.default_batch_size
    eff_venv = venv_dir or tgt.resolve_venv(LAB_VENV)

    with tempfile.TemporaryDirectory(prefix="mlr-lab-run-") as tmp:
        root = Path(tmp)
        work_dir = root / "work"
        out_dir = root / "out"
        work_dir.mkdir(parents=True)
        out_dir.mkdir(parents=True)

        (work_dir / "model.py").write_text(model_source, encoding="utf-8")
        (work_dir / "train.py").write_bytes(train_src)
        data_bind: tuple[Path, str] | None = None
        if mode == "train" and data_path is not None:
            (work_dir / "data").mkdir()
            (work_dir / "data" / tgt.data_mount_name).touch()
            data_bind = (Path(data_path).resolve(), tgt.data_mount_name)

        out_name = "smoke.json" if mode == "smoke" else "metrics.json"
        extra_args = dict(tgt.harness_args)
        if block_size is not None and "block_size" in extra_args:
            extra_args["block_size"] = block_size
        # Place target extra_args BEFORE host-enforced flags so host limits can never be overridden
        train_args: list[str] = []
        for k, v in extra_args.items():
            train_args += [f"--{k.replace('_', '-')}", str(v)]
        train_args += [
            "--mode", mode,
            "--data", f"/work/data/{tgt.data_mount_name}",
            "--out", f"/out/{out_name}",
            "--steps", str(eff_steps),
            "--eval-interval", str(eff_eval),
            "--batch-size", str(eff_batch),
            "--seed", str(seed),
            "--threads", str(threads),
            "--max-mem-mb", str(max_mem_mb),
            "--smoke-checks", ",".join(tgt.smoke_checks),
            "--param-min", str(tgt.param_range[0]),
            "--param-max", str(tgt.param_range[1]),
        ]

        cmd = _build_bwrap_cmd(
            work_dir, out_dir, train_args, venv_dir=eff_venv, data_ro_bind=data_bind, max_mem_mb=max_mem_mb
        )
        max_output_bytes = 4 * 1024 * 1024

        def _tail(f) -> str:
            f.flush()
            size = f.tell()
            f.seek(max(0, size - 4000))
            return f.read().decode("utf-8", errors="replace")[-4000:]

        with tempfile.TemporaryFile() as out_f, tempfile.TemporaryFile() as err_f:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=out_f,
                stderr=err_f,
                start_new_session=True,
            )
            deadline = time.monotonic() + timeout_s
            timed_out = False
            output_overflow = False
            try:
                while proc.poll() is None:
                    if time.monotonic() > deadline:
                        timed_out = True
                        break
                    if (out_f.tell() + err_f.tell()) > max_output_bytes:
                        output_overflow = True
                        break
                    time.sleep(0.05)
            finally:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except OSError:
                        proc.kill()
                    proc.wait()
            stdout_tail = _tail(out_f)
            stderr_tail = _tail(err_f)
            returncode = proc.returncode if proc.returncode is not None else 1

        if timed_out:
            return SandboxResult(
                ok=False,
                metrics={"ok": False, "status": "timeout", "error": f"Timed out after {timeout_s} s"},
                stdout=stdout_tail,
                stderr=f"Timed out after {timeout_s} s",
                returncode=124,
            )
        if output_overflow:
            return SandboxResult(
                ok=False,
                metrics={"ok": False, "status": "error", "error": "Sandbox output exceeded 4 MiB limit"},
                stdout=stdout_tail,
                stderr="Sandbox output exceeded 4 MiB limit",
                returncode=137,
            )

        out_file = out_dir / out_name
        metrics = _read_sandbox_metrics(out_file, mode, target=tgt)
        ok = returncode == 0 and bool(metrics.get("ok"))
        if not ok and "error" not in metrics:
            metrics["error"] = (stderr_tail or stdout_tail or f"exit code {returncode}").strip()[-500:]
        return SandboxResult(
            ok=ok,
            metrics=metrics,
            stdout=stdout_tail,
            stderr=stderr_tail,
            returncode=returncode,
        )
