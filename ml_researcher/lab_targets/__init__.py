"""Nightly Architecture Lab target registry, TOML manifest loader, backlog parser, and hard applicability filter.

Built-in trusted targets live under `ml_researcher/lab_targets/<id>/`.
User-approved custom targets (drafted via the staged repo-import wizard and explicitly reviewed + hash-pinned
by the user) live under `~/.ml_researcher/lab_targets/<id>/`. Unapproved drafts live under
`~/.ml_researcher/lab_staged_targets/<id>/` and are NEVER executed by nightly runs until approved.
"""
from __future__ import annotations

import logging
import math
import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .. import tools
from ..config import DATA_DIR

log = logging.getLogger(__name__)

TARGETS_DIR = Path(__file__).resolve().parent
USER_TARGETS_DIR = Path(os.path.expanduser(os.getenv("LAB_USER_TARGETS_DIR", str(DATA_DIR / "lab_targets"))))
STAGED_TARGETS_DIR = Path(
    os.path.expanduser(os.getenv("LAB_STAGED_TARGETS_DIR", str(DATA_DIR / "lab_staged_targets")))
)
DEFAULT_TARGET_ID = "nanogpt_shakespeare"

_VALID_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
_VALID_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_VALID_FILENAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class TargetManifestError(ValueError):
    """Raised when a lab target manifest is missing or fails schema/security validation."""


@dataclass(frozen=True)
class LabTarget:
    id: str
    name: str
    description: str
    target_dir: Path
    editable_files: tuple[str, ...]
    harness: str
    harness_sha256: str
    data: str
    data_env: str
    data_mount_name: str
    data_sha256: str
    metric: str
    metric_key: str
    metric_label: str
    throughput_key: str
    throughput_label: str
    direction: str
    win_threshold: float
    seeds: int
    default_steps: int
    default_eval_interval: int
    default_batch_size: int
    smoke_checks: tuple[str, ...]
    required_classes: tuple[str, ...]
    param_range: tuple[int, int]
    allowed_metric_keys: tuple[str, ...]
    scout_queries: tuple[str, ...]
    scout_categories: tuple[str, ...]
    title_reject_terms: tuple[str, ...]
    shortlist_rules: str
    contract: str
    venv: str = ""
    min_t_stat: float = 2.5
    harness_args: dict[str, int | float | str] = field(default_factory=dict)

    @property
    def harness_path(self) -> Path:
        return self.target_dir / self.harness

    @property
    def model_path(self) -> Path:
        return self.target_dir / self.editable_files[0]

    @property
    def backlog_path(self) -> Path:
        return self.target_dir / "backlog.txt"

    @property
    def default_repo_dir(self) -> Path:
        """Keep `nanogpt_shakespeare` on `~/.ml_researcher/lab_repo` for backward compatibility; give every other
        target its own isolated git repository under `~/.ml_researcher/lab_repos/<id>`."""
        base = os.getenv("LAB_REPO_DIR", "").strip()
        if self.id == DEFAULT_TARGET_ID:
            return Path(os.path.expanduser(base or str(DATA_DIR / "lab_repo")))
        if base:
            return Path(os.path.expanduser(base)).parent / "lab_repos" / self.id
        return DATA_DIR / "lab_repos" / self.id

    def resolve_venv(self, fallback_venv: Path) -> Path:
        if self.venv.strip():
            return Path(os.path.expanduser(self.venv.strip()))
        return fallback_venv

    def resolve_data_path(self, explicit: Path | None = None, repo_dir: Path | None = None) -> Path:
        candidates: list[Path | None] = [explicit]
        if self.data_env:
            env_val = os.getenv(self.data_env, "").strip()
            if env_val:
                candidates.append(Path(os.path.expanduser(env_val)))
        if self.data:
            candidates.append(Path(os.path.expanduser(self.data)))
        if repo_dir is not None:
            candidates.append(repo_dir / "data" / self.data_mount_name)
        candidates.append(self.default_repo_dir / "data" / self.data_mount_name)
        for p in candidates:
            if p is not None and p.is_file() and p.stat().st_size > 0:
                return p
        raise FileNotFoundError(
            f"Dataset for target '{self.id}' not found. Expected at '{self.data}'"
            + (f" (or env {self.data_env})" if self.data_env else "")
            + ". Download it once manually (see README Nightly Lab setup); datasets are never downloaded at runtime."
        )


def _require_str(raw: dict, key: str, allow_empty: bool = False) -> str:
    val = raw.get(key)
    if not isinstance(val, str) or (not allow_empty and not val.strip()):
        raise TargetManifestError(f"manifest field '{key}' must be a non-empty string")
    return val.strip()


def _require_str_list(raw: dict, key: str, allow_empty: bool = False) -> tuple[str, ...]:
    val = raw.get(key)
    if not isinstance(val, list) or not all(isinstance(x, str) and x.strip() for x in val):
        raise TargetManifestError(f"manifest field '{key}' must be a list of strings")
    if not allow_empty and not val:
        raise TargetManifestError(f"manifest field '{key}' cannot be empty")
    return tuple(x.strip() for x in val)


def load_target_from_dir(target_dir: Path) -> LabTarget:
    """Load and strictly validate a `LabTarget` from `<target_dir>/lab_target.toml`."""
    manifest = target_dir / "lab_target.toml"
    if not manifest.is_file():
        raise TargetManifestError(f"missing manifest: {manifest}")
    try:
        raw = tomllib.loads(manifest.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError, OSError) as e:
        raise TargetManifestError(f"invalid TOML in {manifest}: {e}") from e

    tid = _require_str(raw, "id")
    if not _VALID_ID.match(tid):
        raise TargetManifestError(f"invalid target id '{tid}'")
    if target_dir.name != tid:
        raise TargetManifestError(f"target id '{tid}' must match directory name '{target_dir.name}'")

    editable = _require_str_list(raw, "editable_files")
    if editable != ("model.py",):
        raise TargetManifestError(f"editable_files must be ['model.py'], got {list(editable)}")
    if not (target_dir / editable[0]).is_file():
        raise TargetManifestError(f"missing baseline editable file: {target_dir / editable[0]}")

    harness = _require_str(raw, "harness")
    if not _VALID_FILENAME.match(harness) or not (target_dir / harness).is_file():
        raise TargetManifestError(f"invalid or missing harness '{harness}' in {target_dir}")
    harness_sha = _require_str(raw, "harness_sha256").lower()
    if not _VALID_SHA256.match(harness_sha):
        raise TargetManifestError("harness_sha256 must be a 64-char lowercase hex SHA-256")

    data = _require_str(raw, "data")
    data_env = _require_str(raw, "data_env", allow_empty=True) if "data_env" in raw else ""
    data_mount = _require_str(raw, "data_mount_name") if "data_mount_name" in raw else Path(data).name
    if not _VALID_FILENAME.match(data_mount):
        raise TargetManifestError(f"invalid data_mount_name '{data_mount}'")
    data_sha = _require_str(raw, "data_sha256").lower()
    if not _VALID_SHA256.match(data_sha):
        raise TargetManifestError("data_sha256 must be a 64-char lowercase hex SHA-256")

    metric = _require_str(raw, "metric")
    direction = _require_str(raw, "direction").lower()
    if direction not in ("lower", "higher"):
        raise TargetManifestError(f"direction must be 'lower' or 'higher', got '{direction}'")

    win_threshold = raw.get("win_threshold")
    if (
        not isinstance(win_threshold, (int, float))
        or isinstance(win_threshold, bool)
        or not math.isfinite(float(win_threshold))
        or float(win_threshold) <= 0
    ):
        raise TargetManifestError("win_threshold must be a positive number")

    min_t_stat = raw.get("min_t_stat", 2.5)
    if (
        not isinstance(min_t_stat, (int, float))
        or isinstance(min_t_stat, bool)
        or not math.isfinite(float(min_t_stat))
        or float(min_t_stat) <= 0
    ):
        raise TargetManifestError("min_t_stat must be a positive number")

    seeds = raw.get("seeds", 1)
    if not isinstance(seeds, int) or isinstance(seeds, bool) or seeds < 1 or seeds > 10:
        raise TargetManifestError("seeds must be an integer between 1 and 10")

    prange = raw.get("param_range")
    if (
        not isinstance(prange, list)
        or len(prange) != 2
        or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in prange)
        or prange[0] >= prange[1]
    ):
        raise TargetManifestError("param_range must be [min_params, max_params] with 0 < min < max")

    h_args = raw.get("harness_args", {})
    if not isinstance(h_args, dict) or not all(
        isinstance(k, str) and isinstance(v, (int, float, str)) and not isinstance(v, bool)
        for k, v in h_args.items()
    ):
        raise TargetManifestError("harness_args must be a table of simple scalar values")

    def _req_pos_int(key: str, default: int, minimum: int = 1) -> int:
        val = raw.get(key, default)
        if not isinstance(val, int) or isinstance(val, bool) or val < minimum:
            raise TargetManifestError(f"manifest field '{key}' must be an integer >= {minimum}")
        return val

    default_steps = _req_pos_int("default_steps", 300, minimum=10)
    default_eval_interval = _req_pos_int("default_eval_interval", max(10, default_steps // 6), minimum=1)
    default_batch_size = _req_pos_int("default_batch_size", 16, minimum=1)

    return LabTarget(
        id=tid,
        name=_require_str(raw, "name") if "name" in raw else tid,
        description=_require_str(raw, "description"),
        target_dir=target_dir.resolve(),
        editable_files=editable,
        harness=harness,
        harness_sha256=harness_sha,
        data=data,
        data_env=data_env,
        data_mount_name=data_mount,
        data_sha256=data_sha,
        metric=metric,
        metric_key=_require_str(raw, "metric_key") if "metric_key" in raw else f"final_{metric}",
        metric_label=_require_str(raw, "metric_label") if "metric_label" in raw else metric,
        throughput_key=_require_str(raw, "throughput_key") if "throughput_key" in raw else "tokens_per_sec",
        throughput_label=_require_str(raw, "throughput_label") if "throughput_label" in raw else "tok/s",
        direction=direction,
        win_threshold=float(win_threshold),
        min_t_stat=float(min_t_stat),
        seeds=seeds,
        default_steps=default_steps,
        default_eval_interval=default_eval_interval,
        default_batch_size=default_batch_size,
        smoke_checks=_require_str_list(raw, "smoke_checks"),
        required_classes=_require_str_list(raw, "required_classes"),
        param_range=(prange[0], prange[1]),
        allowed_metric_keys=_require_str_list(raw, "allowed_metric_keys", allow_empty=True)
        if "allowed_metric_keys" in raw
        else (),
        scout_queries=_require_str_list(raw, "scout_queries"),
        scout_categories=_require_str_list(raw, "scout_categories"),
        title_reject_terms=_require_str_list(raw, "title_reject_terms", allow_empty=True),
        shortlist_rules=_require_str(raw, "shortlist_rules"),
        contract=_require_str(raw, "contract"),
        venv=_require_str(raw, "venv", allow_empty=True) if "venv" in raw else "",
        harness_args=dict(h_args),
    )


def list_targets(targets_dir: Path | None = None, include_user: bool = True) -> list[LabTarget]:
    """Return all valid built-in targets plus user-approved targets under `USER_TARGETS_DIR`,
    sorted with `nanogpt_shakespeare` first. Built-in IDs always take precedence; broken user targets are
    logged and skipped so they never break built-in targets or the Lab UI."""
    builtin_root = (targets_dir or TARGETS_DIR).resolve()
    roots: list[tuple[Path, bool]] = [(builtin_root, False)]
    if targets_dir is None and include_user:
        uroot = USER_TARGETS_DIR.resolve()
        if uroot != builtin_root:
            roots.append((uroot, True))

    found: list[LabTarget] = []
    seen_ids: set[str] = set()
    for root, is_user_root in roots:
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if child.name.startswith(".") or not child.is_dir() or not (child / "lab_target.toml").is_file():
                continue
            try:
                tgt = load_target_from_dir(child)
            except Exception as e:
                if is_user_root:
                    log.warning("Skipping broken user target '%s': %s", child.name, e)
                    continue
                raise
            if tgt.id not in seen_ids:
                seen_ids.add(tgt.id)
                found.append(tgt)
    found.sort(key=lambda t: (0 if t.id == DEFAULT_TARGET_ID else 1, t.id))
    return found


def load_target(target_id: str = DEFAULT_TARGET_ID, targets_dir: Path | None = None) -> LabTarget:
    tid = (target_id or DEFAULT_TARGET_ID).strip()
    if not _VALID_ID.match(tid):
        raise TargetManifestError(f"invalid target id '{tid}'")
    roots = [(targets_dir or TARGETS_DIR).resolve()]
    if targets_dir is None:
        roots.append(USER_TARGETS_DIR.resolve())
    for root in roots:
        tdir = root / tid
        if tdir.is_dir() and (tdir / "lab_target.toml").is_file():
            return load_target_from_dir(tdir)
    avail = [t.id for t in list_targets(targets_dir)]
    raise TargetManifestError(f"unknown target '{tid}' (available: {', '.join(avail) or 'none'})")


def list_staged_targets(staged_dir: Path | None = None) -> list[Path]:
    """Return directories of complete, pending (unapproved) staged target drafts."""
    root = (staged_dir or STAGED_TARGETS_DIR).resolve()
    if not root.is_dir():
        return []
    return [
        child for child in sorted(root.iterdir())
        if not child.name.startswith(".")
        and child.is_dir()
        and (child / "lab_target.toml").is_file()
        and (child / "model.py").is_file()
        and (child / "draft_meta.json").is_file()
    ]


def load_backlog(target: LabTarget) -> list[str]:
    """Read classic arXiv IDs from `<target>/backlog.txt` (ignoring `#` comments and blank lines)."""
    path = target.backlog_path
    if not path.is_file():
        return []
    ids: list[str] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        body = line.split("#", 1)[0].strip()
        if not body:
            continue
        parsed = tools._parse_arxiv_id(body)
        aid = parsed[1] if parsed else body
        if aid not in seen:
            seen.add(aid)
            ids.append(aid)
    return ids


def pre_filter_candidate(candidate: dict, target: LabTarget) -> tuple[bool, str]:
    """Hard deterministic applicability filter run BEFORE the shortlist LLM.

    Drops candidates when none of their arXiv categories (`categories` + `primary_category`) overlap
    `target.scout_categories`, or when their title matches any term in `target.title_reject_terms`.
    Returns `(accepted, rejection_reason)`.
    """
    primary_cat = (candidate.get("primary_category") or "").strip()
    cats: list[str] = []
    for raw_c in (candidate.get("categories") or []):
        c = str(raw_c).strip()
        if c and c not in cats:
            cats.append(c)
    if primary_cat and primary_cat not in cats:
        cats.insert(0, primary_cat)

    if cats and target.scout_categories and not any(c in target.scout_categories for c in cats):
        label = f"categories {cats}" if len(cats) > 1 else f"primary category '{cats[0]}'"
        return False, f"{label} outside target categories {list(target.scout_categories)}"

    title = (candidate.get("title") or "").strip()
    if title and target.title_reject_terms:
        low_title = title.lower()
        for term in target.title_reject_terms:
            t = term.lower().strip()
            if not t:
                continue
            # Match whole word/phrase (+ optional plural s/es) so 'vit'/'image' match 'ViTs'/'Images' but not 'gravity'
            if re.search(rf"(?<![a-z0-9]){re.escape(t)}(?:s|es)?(?![a-z0-9])", low_title):
                return False, f"title matches rejected term '{term}' for target '{target.id}'"
    return True, ""
