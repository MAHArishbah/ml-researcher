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
import stat
import subprocess
import tempfile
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

ALLOWED_IMPORTS = frozenset({
    "__future__",
    "collections",
    "dataclasses",
    "functools",
    "itertools",
    "math",
    "numbers",
    "operator",
    "torch",
    "torch.nn",
    "torch.nn.functional",
    "torch.utils",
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

FORBIDDEN_ATTRS = frozenset({
    "_C",
    "__builtins__",
    "__class__",
    "__code__",
    "__dict__",
    "__globals__",
    "__import__",
    "__loader__",
    "__mro__",
    "__spec__",
    "__subclasses__",
    "builtins",
    "cpp_extension",
    "ctypes",
    "execv",
    "execve",
    "fork",
    "from_file",
    "hub",
    "importlib",
    "jit",
    "link",
    "load",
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
                    full = f"{node.module}.{alias.name}"
                    if alias.name in FORBIDDEN_ATTRS or (
                        node.module == "torch" and alias.name in ("load", "save", "hub", "jit", "serialization")
                    ):
                        errors.append(f"forbidden imported symbol '{full}' (line {node.lineno})")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                errors.append(f"forbidden builtin call '{node.func.id}()' (line {node.lineno})")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS:
                errors.append(f"forbidden attribute access '.{node.attr}' (line {node.lineno})")
        elif isinstance(node, ast.Name) and node.id in ("__builtins__", "__loader__", "__spec__"):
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
    """Check whether bubblewrap and the target's minimal PyTorch venv are available."""
    bw = bwrap_path()
    if not bw:
        return False, "bubblewrap (bwrap) is not installed (sudo apt install bubblewrap)"
    venv = target.resolve_venv(LAB_VENV) if target is not None else LAB_VENV
    py = venv / "bin" / "python"
    if not py.is_file():
        return False, f"minimal PyTorch venv missing at {venv}"
    tasks = f", TasksMax={TASKS_MAX}" if _systemd_scope_available() else ""
    return True, f"bwrap={bw}, venv={venv}{tasks}"


def _build_bwrap_cmd(
    work_dir: Path,
    out_dir: Path,
    train_args: list[str],
    venv_dir: Path | None = None,
    use_systemd_scope: bool = True,
    data_ro_bind: tuple[Path, str] | None = None,
) -> list[str]:
    bw = bwrap_path()
    if not bw:
        raise SandboxError("bubblewrap (bwrap) is required to run AI-generated code safely (fail-closed).")
    venv = (venv_dir or LAB_VENV).resolve()
    if not (venv / "bin" / "python").is_file():
        raise SandboxError(f"minimal PyTorch venv not found at {venv}")

    prefix: list[str] = []
    if use_systemd_scope and _systemd_scope_available():
        sr = shutil.which("systemd-run")
        if sr:
            prefix = [sr, "--user", "--scope", "-q", "-p", f"TasksMax={TASKS_MAX}", "--"]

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
        train_args = [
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
        extra_args = dict(tgt.harness_args)
        if block_size is not None and "block_size" in extra_args:
            extra_args["block_size"] = block_size
        for k, v in extra_args.items():
            train_args += [f"--{k.replace('_', '-')}", str(v)]

        cmd = _build_bwrap_cmd(work_dir, out_dir, train_args, venv_dir=eff_venv, data_ro_bind=data_bind)
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as e:
            return SandboxResult(
                ok=False,
                metrics={"ok": False, "status": "timeout", "error": f"Timed out after {timeout_s} s"},
                stdout=(e.stdout or "")[-4000:] if isinstance(e.stdout, str) else "",
                stderr=f"Timed out after {timeout_s} s",
                returncode=124,
            )

        out_file = out_dir / out_name
        metrics = _read_sandbox_metrics(out_file, mode, target=tgt)
        ok = proc.returncode == 0 and bool(metrics.get("ok"))
        if not ok and "error" not in metrics:
            metrics["error"] = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()[-500:]
        return SandboxResult(
            ok=ok,
            metrics=metrics,
            stdout=(proc.stdout or "")[-4000:],
            stderr=(proc.stderr or "")[-4000:],
            returncode=proc.returncode,
        )
