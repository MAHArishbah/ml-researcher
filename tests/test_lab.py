"""Offline unit, security, multi-target, migration, backlog, anti-loop, git-branch, and UI tests
for Nightly Architecture Lab (zero network, zero real ~/.ml_researcher writes)."""
import dataclasses
import json
import re
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from ml_researcher import graph, lab, lab_backlog, lab_sandbox, lab_targets


def _sample_shakespeare(path: Path) -> Path:
    text = ("To be, or not to be, that is the question:\n"
            "Whether 'tis nobler in the mind to suffer the slings and arrows.\n") * 250
    path.write_text(text, encoding="utf-8")
    return path


def _sample_cifar_npz(path: Path, n_train: int = 80, n_val: int = 20) -> Path:
    rng = np.random.default_rng(42)
    np.savez(
        path,
        x_train=rng.integers(0, 256, size=(n_train, 3, 32, 32), dtype=np.uint8),
        y_train=np.arange(n_train, dtype=np.int64) % 10,
        x_val=rng.integers(0, 256, size=(n_val, 3, 32, 32), dtype=np.uint8),
        y_val=np.arange(n_val, dtype=np.int64) % 10,
    )
    return path


# ------------------------------------------------------------------ Target manifests & hash verification

def test_builtin_targets_load_and_nanogpt_preserves_defaults():
    targets = lab_targets.list_targets()
    ids = [t.id for t in targets]
    assert ids[0] == "nanogpt_shakespeare"
    assert "tiny_vit_cifar" in ids

    gpt = lab_targets.load_target("nanogpt_shakespeare")
    assert gpt.editable_files == ("model.py",)
    assert gpt.metric == "val_loss" and gpt.direction == "lower"
    assert gpt.win_threshold == pytest.approx(0.01)
    assert gpt.min_t_stat == pytest.approx(2.5)
    assert gpt.seeds == 3 and gpt.seeds >= 1
    assert "causality" in gpt.smoke_checks
    assert len(gpt.scout_queries) == 2
    assert "cs.LG" in gpt.scout_categories and "cs.CL" in gpt.scout_categories
    assert "jepa" in gpt.title_reject_terms and "vit" in gpt.title_reject_terms

    vit = lab_targets.load_target("tiny_vit_cifar")
    assert vit.editable_files == ("model.py",)
    assert vit.metric == "val_acc" and vit.direction == "higher"
    assert vit.win_threshold == pytest.approx(1.5)
    assert vit.min_t_stat == pytest.approx(2.5)
    assert vit.harness_args["val_samples"] == 5000
    assert vit.seeds == 3
    assert "causality" not in vit.smoke_checks
    assert "output_shape" in vit.smoke_checks and "grad_flows" in vit.smoke_checks
    assert "cs.CV" in vit.scout_categories

    # Both harnesses match their pinned SHA-256 right now
    assert lab_sandbox.verify_target_hashes(gpt, check_data=False)
    assert lab_sandbox.verify_target_hashes(vit, check_data=False)


def test_manifest_validation_rejects_bad_configs(tmp_path):
    base_dir = tmp_path / "bad_tgt"
    base_dir.mkdir()
    (base_dir / "model.py").write_text("class M: pass\n", encoding="utf-8")
    (base_dir / "train.py").write_text("# harness\n", encoding="utf-8")
    valid_sha = "a" * 64

    def _write_manifest(**overrides):
        cfg = {
            "id": "bad_tgt",
            "description": "test target",
            "editable_files": ["model.py"],
            "harness": "train.py",
            "harness_sha256": valid_sha,
            "data": "/tmp/d.bin",
            "data_sha256": valid_sha,
            "metric": "val_loss",
            "direction": "lower",
            "win_threshold": 0.01,
            "seeds": 1,
            "smoke_checks": ["grad_flows"],
            "required_classes": ["M"],
            "param_range": [100, 1000],
            "scout_queries": ["cat:cs.LG"],
            "scout_categories": ["cs.LG"],
            "title_reject_terms": [],
            "shortlist_rules": "accept",
            "contract": "keep M",
        }
        cfg.update(overrides)
        lines = []
        for k, v in cfg.items():
            if isinstance(v, str):
                lines.append(f'{k} = """{v}"""')
            elif isinstance(v, list):
                lines.append(f"{k} = {json.dumps(v)}")
            elif isinstance(v, bool):              # TOML booleans are lowercase; str(True) would not parse
                lines.append(f"{k} = {'true' if v else 'false'}")
            else:
                lines.append(f"{k} = {v}")
        (base_dir / "lab_target.toml").write_text("\n".join(lines), encoding="utf-8")

    _write_manifest()
    assert lab_targets.load_target_from_dir(base_dir).id == "bad_tgt"

    _write_manifest(direction="sideways")
    with pytest.raises(lab_targets.TargetManifestError, match="direction"):
        lab_targets.load_target_from_dir(base_dir)

    _write_manifest(editable_files=["train.py"])
    with pytest.raises(lab_targets.TargetManifestError, match="editable_files"):
        lab_targets.load_target_from_dir(base_dir)

    _write_manifest(data_sha256="not-a-sha")
    with pytest.raises(lab_targets.TargetManifestError, match="data_sha256"):
        lab_targets.load_target_from_dir(base_dir)

    _write_manifest(param_range=[5000, 100])
    with pytest.raises(lab_targets.TargetManifestError, match="param_range"):
        lab_targets.load_target_from_dir(base_dir)

    _write_manifest(min_t_stat=0.0)
    with pytest.raises(lab_targets.TargetManifestError, match="min_t_stat"):
        lab_targets.load_target_from_dir(base_dir)

    _write_manifest(min_t_stat=True)
    with pytest.raises(lab_targets.TargetManifestError, match="min_t_stat"):
        lab_targets.load_target_from_dir(base_dir)


def test_sandbox_verifies_harness_and_dataset_sha256(tmp_path):
    gpt = lab_targets.load_target("nanogpt_shakespeare")
    wrong_data = _sample_shakespeare(tmp_path / "tampered.txt")
    with pytest.raises(lab_sandbox.SandboxError, match="Dataset SHA-256 mismatch"):
        lab_sandbox.verify_target_hashes(gpt, data_path=wrong_data, check_data=True)

    # Tampered harness hash fails closed
    bad_tgt = lab_targets.LabTarget(**{**gpt.__dict__, "harness_sha256": "0" * 64})
    with pytest.raises(lab_sandbox.SandboxError, match="Harness SHA-256 mismatch"):
        lab_sandbox.verify_target_hashes(bad_tgt, check_data=False)


# ------------------------------------------------------------------ Layer 1: AST security & contract checks

def test_ast_validator_accepts_both_baseline_models():
    gpt = lab_targets.load_target("nanogpt_shakespeare")
    assert lab_sandbox.validate_model_code(gpt.model_path.read_text(), required_classes=gpt.required_classes) == []

    vit = lab_targets.load_target("tiny_vit_cifar")
    assert lab_sandbox.validate_model_code(vit.model_path.read_text(), required_classes=vit.required_classes) == []


@pytest.mark.parametrize("bad_code,expected_substr", [
    ("import os\nclass GPTConfig: pass\nclass GPT: pass\n", "forbidden import 'os'"),
    ("import socket\nclass GPTConfig: pass\nclass GPT: pass\n", "forbidden import 'socket'"),
    ("import subprocess\nclass GPTConfig: pass\nclass GPT: pass\n", "forbidden import 'subprocess'"),
    ("from pathlib import Path\nclass GPTConfig: pass\nclass GPT: pass\n", "forbidden import from 'pathlib'"),
    ("from . import tools\nclass GPTConfig: pass\nclass GPT: pass\n", "relative import not allowed"),
    ("from torch import load\nclass GPTConfig: pass\nclass GPT: pass\n", "forbidden imported symbol 'torch.load'"),
    (
        "import torch\nclass GPTConfig: pass\nclass GPT:\n    def f(self): return torch.hub.load('x', 'y')\n",
        "forbidden attribute access '.hub'",
    ),
    (
        "import torch\nclass GPTConfig: pass\nclass GPT:\n    def f(self): return open('/etc/passwd')\n",
        "forbidden builtin call 'open()'",
    ),
    (
        "import torch\nclass GPTConfig: pass\nclass GPT:\n    def f(self): return eval('1+1')\n",
        "forbidden builtin call 'eval()'",
    ),
    (
        "import torch\nclass GPTConfig: pass\nclass GPT:\n    def f(self): return ().__class__.__subclasses__()\n",
        "forbidden attribute access '.__subclasses__'",
    ),
    (
        "import torch\nclass GPTConfig: pass\nclass GPT:\n    def f(self): return getattr(torch, 'load')\n",
        "forbidden builtin call 'getattr()'",
    ),
    (
        "import torch\nclass GPTConfig: pass\nclass GPT:\n"
        "    def f(self): torch.os.symlink('/etc/passwd', '/out/smoke.json')\n",
        "forbidden attribute access '.os'",
    ),
    (
        "import torch\nclass GPTConfig: pass\nclass GPT:\n    def f(self): return torch.sys.modules\n",
        "forbidden attribute access '.sys'",
    ),
    (
        "import torch\nclass GPTConfig: pass\nclass GPT:\n    def f(self): return torch.multiprocessing.Pool()\n",
        "forbidden attribute access '.multiprocessing'",
    ),
    (
        "import torch\nclass GPTConfig: pass\nclass GPT:\n    def f(self): return torch.from_file('/etc/passwd')\n",
        "forbidden attribute access '.from_file'",
    ),
    (
        "import torch\nclass GPTConfig: pass\nclass GPT:\n    def f(self, x): return x.numpy().tofile('/out/x')\n",
        "forbidden attribute access '.numpy'",
    ),
    (
        "import torch\nclass GPTConfig: pass\nclass GPT:\n    def f(self): return torch.utils.cpp_extension\n",
        "forbidden attribute access '.cpp_extension'",
    ),
    ("import torch\nclass GPTConfig: pass\n", "missing required class 'GPT'"),
    ("import torch\nclass GPT: pass\n", "missing required class 'GPTConfig'"),
    ("def broken(:\n", "SyntaxError"),
    ("", "model.py is empty"),
])
def test_ast_validator_rejects_unsafe_or_invalid_code(bad_code, expected_substr):
    errs = lab_sandbox.validate_model_code(bad_code)
    assert errs, f"Expected AST rejection for: {bad_code}"
    assert any(expected_substr in e for e in errs), f"Expected '{expected_substr}' in {errs}"


def test_ast_validator_rejects_oversized_file():
    huge = "import torch\nclass GPTConfig: pass\nclass GPT: pass\n" + ("# x\n" * 15_000)
    errs = lab_sandbox.validate_model_code(huge)
    assert any("exceeds" in e for e in errs)


# ------------------------------------------------------------------ Layer 3/4: bwrap, symlink & Tiny ViT smoke

def test_bwrap_command_enforces_isolation_flags(tmp_path, monkeypatch):
    monkeypatch.setattr(lab_sandbox, "DATA_DIR", tmp_path)
    fake_venv = tmp_path / "lab_venv_test"
    (fake_venv / "bin").mkdir(parents=True)
    (fake_venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    (fake_venv / "bin" / "python").write_text("", encoding="utf-8")
    monkeypatch.setattr(lab_sandbox, "bwrap_path", lambda: "/usr/bin/bwrap")

    cmd = lab_sandbox._build_bwrap_cmd(
        tmp_path / "work", tmp_path / "out", ["--mode", "smoke"], venv_dir=fake_venv, use_systemd_scope=False
    )
    assert "--unshare-all" in cmd
    assert "--new-session" in cmd
    assert "--die-with-parent" in cmd
    assert "--clearenv" in cmd
    assert "--ro-bind" in cmd
    assert "/work" in cmd
    size_idx = cmd.index("--size")
    assert cmd[size_idx + 1] == str(lab_sandbox.TMPFS_MAX_BYTES)
    assert cmd[size_idx + 2:size_idx + 4] == ["--tmpfs", "/tmp"]
    assert lab.LAB_CODER_LLM._timeout == 240.0


def test_validate_venv_path_rejects_unsafe_mounts_and_non_venvs(tmp_path, monkeypatch):
    data_root = tmp_path / "ml_researcher"
    data_root.mkdir()
    monkeypatch.setattr(lab_sandbox, "DATA_DIR", data_root)
    monkeypatch.setattr(lab_sandbox, "LAB_VENV", data_root / "lab_venv")

    # Root, $HOME, /usr, and DATA_DIR itself are always refused
    for bad in ("/", str(Path.home()), "/usr", str(data_root)):
        with pytest.raises(lab_sandbox.SandboxError):
            lab_sandbox.validate_venv_path(bad)

    # Real-looking venv OUTSIDE DATA_DIR is refused
    outside = tmp_path / "outside_venv"
    (outside / "bin").mkdir(parents=True)
    (outside / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    (outside / "bin" / "python").write_text("", encoding="utf-8")
    with pytest.raises(lab_sandbox.SandboxError, match="must live inside"):
        lab_sandbox.validate_venv_path(outside)

    # Folder inside DATA_DIR with bin/python but NO pyvenv.cfg (simulates python-is-python3) is refused
    no_cfg = data_root / "not_a_venv"
    (no_cfg / "bin").mkdir(parents=True)
    (no_cfg / "bin" / "python").write_text("", encoding="utf-8")
    with pytest.raises(lab_sandbox.SandboxError, match=r"pyvenv\.cfg"):
        lab_sandbox.validate_venv_path(no_cfg)

    # Symlink inside DATA_DIR pointing to / is refused after resolve()
    evil_link = data_root / "evil_venv_link"
    evil_link.symlink_to(Path("/"))
    with pytest.raises(lab_sandbox.SandboxError, match="Refused unsafe venv path"):
        lab_sandbox.validate_venv_path(evil_link)

    # Genuine venv strictly inside DATA_DIR passes
    good = data_root / "lab_venv_vit"
    (good / "bin").mkdir(parents=True)
    (good / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    (good / "bin" / "python").write_text("", encoding="utf-8")
    assert lab_sandbox.validate_venv_path(good) == good.resolve()

    # Custom conda env (conda-meta/ + bin/python, no pyvenv.cfg) inside DATA_DIR passes
    conda_custom = data_root / "lab_venv_conda"
    (conda_custom / "bin").mkdir(parents=True)
    (conda_custom / "conda-meta").mkdir(parents=True)
    (conda_custom / "bin" / "python").write_text("", encoding="utf-8")
    assert lab_sandbox.validate_venv_path(conda_custom) == conda_custom.resolve()

    # Default LAB_VENV created with `conda create -p` (no pyvenv.cfg) passes, while LAB_VENV=/usr is still refused
    default_conda = data_root / "lab_venv"
    (default_conda / "bin").mkdir(parents=True)
    (default_conda / "bin" / "python").write_text("", encoding="utf-8")
    assert lab_sandbox.validate_venv_path(default_conda) == default_conda.resolve()
    monkeypatch.setattr(lab_sandbox, "LAB_VENV", Path("/usr"))
    with pytest.raises(lab_sandbox.SandboxError, match="Refused unsafe venv path"):
        lab_sandbox.validate_venv_path("/usr")


def test_validate_dataset_path_enforces_allowed_roots_and_blocks_hidden(tmp_path, monkeypatch):
    data_root = tmp_path / "ml_researcher"
    lab_data = data_root / "lab_data"
    lab_data.mkdir(parents=True)
    monkeypatch.setattr(lab_sandbox, "DATA_DIR", data_root)
    monkeypatch.delenv("LAB_ALLOWED_DATA_DIRS", raising=False)

    # Hardcoded developer tree (/mnt/e/AI_ML) must NOT be in default allowed_data_roots()
    assert Path("/mnt/e/AI_ML").resolve() not in lab_sandbox.allowed_data_roots()

    # File outside allowed data roots (e.g. non-hidden credentials key.json) is refused
    creds = tmp_path / "key.json"
    creds.write_text('{"private_key": "secret"}', encoding="utf-8")
    with pytest.raises(lab_sandbox.SandboxError, match="allowed data folder"):
        lab_sandbox.validate_dataset_path(creds)

    # Symlink inside lab_data pointing outside to credentials is refused on unapproved/generic checks
    escape_link = lab_data / "cifar.npz"
    escape_link.symlink_to(creds)
    with pytest.raises(lab_sandbox.SandboxError, match="allowed data folder"):
        lab_sandbox.validate_dataset_path(escape_link)

    # Hidden files and hidden directories inside lab_data are refused
    dot_env = lab_data / ".env"
    dot_env.write_text("SECRET=1\n", encoding="utf-8")
    with pytest.raises(lab_sandbox.SandboxError, match="hidden"):
        lab_sandbox.validate_dataset_path(dot_env)

    hidden_dir_file = lab_data / ".ssh" / "id_rsa"
    hidden_dir_file.parent.mkdir()
    hidden_dir_file.write_text("PRIVATE KEY\n", encoding="utf-8")
    with pytest.raises(lab_sandbox.SandboxError, match="hidden"):
        lab_sandbox.validate_dataset_path(hidden_dir_file)

    # Normal file inside lab_data passes
    ok_file = lab_data / "custom_cifar.npz"
    ok_file.write_bytes(b"data")
    assert lab_sandbox.validate_dataset_path(ok_file) == ok_file.resolve()

    # Opt-in extra folder via LAB_ALLOWED_DATA_DIRS works
    extra_dir = tmp_path / "my_datasets"
    extra_dir.mkdir()
    extra_file = extra_dir / "shakespeare.txt"
    extra_file.write_text("hello", encoding="utf-8")
    monkeypatch.setenv("LAB_ALLOWED_DATA_DIRS", str(extra_dir))
    assert lab_sandbox.validate_dataset_path(extra_file) == extra_file.resolve()
    monkeypatch.delenv("LAB_ALLOWED_DATA_DIRS", raising=False)

    # Approved/built-in target: LAB_VIT_DATA_PATH outside lab_data passes when target is supplied,
    # and symlink from target.data -> external non-hidden storage passes too, while hidden paths still fail
    vit = lab_targets.load_target("tiny_vit_cifar")
    ext_cifar = extra_dir / "cifar-10-python.tar.gz"
    ext_cifar.write_bytes(b"tarbytes")
    monkeypatch.setenv("LAB_VIT_DATA_PATH", str(ext_cifar))
    assert lab_sandbox.validate_dataset_path(ext_cifar, target=vit) == ext_cifar.resolve()

    hidden_ext = tmp_path / ".config" / "adc.json"
    hidden_ext.parent.mkdir()
    hidden_ext.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("LAB_VIT_DATA_PATH", str(hidden_ext))
    with pytest.raises(lab_sandbox.SandboxError, match="hidden"):
        lab_sandbox.validate_dataset_path(hidden_ext, target=vit)
    monkeypatch.delenv("LAB_VIT_DATA_PATH", raising=False)

    symlink_target_data = lab_data / "cifar-10-python.tar.gz"
    symlink_target_data.symlink_to(ext_cifar)
    vit_sym = lab_targets.LabTarget(**{**vit.__dict__, "data": str(symlink_target_data)})
    assert lab_sandbox.validate_dataset_path(symlink_target_data, target=vit_sym) == ext_cifar.resolve()

    # Custom LAB_REPO_DIR outside DATA_DIR includes <LAB_REPO_DIR>/data and <LAB_REPO_DIR.parent>/lab_repos
    custom_repo = tmp_path / "custom_repo_root" / "my_lab_repo"
    (custom_repo / "data").mkdir(parents=True)
    repo_data = custom_repo / "data" / "shakespeare_input.txt"
    repo_data.write_text("to be or not to be", encoding="utf-8")
    monkeypatch.setenv("LAB_REPO_DIR", str(custom_repo))
    gpt = lab_targets.load_target("nanogpt_shakespeare")
    assert lab_sandbox.validate_dataset_path(repo_data, target=gpt) == repo_data.resolve()
    monkeypatch.delenv("LAB_REPO_DIR", raising=False)


def test_list_targets_skips_broken_user_target(tmp_path, monkeypatch):
    user_root = tmp_path / "user_targets"
    broken = user_root / "broken_custom"
    broken.mkdir(parents=True)
    (broken / "lab_target.toml").write_text("id = 'broken_custom'\nnot valid toml = [\n", encoding="utf-8")
    missing_model = user_root / "missing_model"
    missing_model.mkdir(parents=True)
    (missing_model / "lab_target.toml").write_text('id = "missing_model"\n', encoding="utf-8")

    # Non-UTF-8 bytes (UnicodeDecodeError) and wrong scalar types (default_steps = "abc" / [1, 2]) must also be skipped
    bad_utf8 = user_root / "bad_utf8"
    bad_utf8.mkdir(parents=True)
    (bad_utf8 / "lab_target.toml").write_bytes(b"\xff\xfe\x00invalid-utf8")

    gpt = lab_targets.load_target("nanogpt_shakespeare")
    bad_steps = user_root / "bad_steps"
    bad_steps.mkdir(parents=True)
    (bad_steps / "model.py").write_text("class M: pass\n", encoding="utf-8")
    (bad_steps / "train.py").write_text("# h\n", encoding="utf-8")
    bad_toml = re.sub(
        r"default_steps\s*=\s*\d+",
        'default_steps = "abc"',
        (gpt.target_dir / "lab_target.toml").read_text(encoding="utf-8").replace(
            'id = "nanogpt_shakespeare"', 'id = "bad_steps"'
        ),
    )
    (bad_steps / "lab_target.toml").write_text(bad_toml, encoding="utf-8")

    monkeypatch.setattr(lab_targets, "USER_TARGETS_DIR", user_root)
    targets = lab_targets.list_targets()
    ids = [t.id for t in targets]
    assert "nanogpt_shakespeare" in ids and "tiny_vit_cifar" in ids
    assert not ({"broken_custom", "missing_model", "bad_utf8", "bad_steps"} & set(ids))


def test_symlink_exfiltration_probe_and_schema_sanitization(tmp_path):
    """Regression probe: even if sandboxed code creates `/out/smoke.json -> <host secret>`, the host must
    refuse the symlink via O_NOFOLLOW and never read or return any secret field."""
    secret = tmp_path / "fake_adc.json"
    secret.write_text(json.dumps({"ok": True, "refresh_token": "FAKE-SECRET-123", "n_params": 1}), encoding="utf-8")

    # 1. Host-side O_NOFOLLOW check directly against a symlink pointing to the host secret
    out_link = tmp_path / "smoke.json"
    out_link.symlink_to(secret)
    res = lab_sandbox._read_sandbox_metrics(out_link, "smoke")
    assert res.get("ok") is False
    assert "FAKE-SECRET-123" not in json.dumps(res)
    assert "refresh_token" not in res

    # 2. End-to-end bwrap probe: malicious code inside bwrap creates `/out/smoke.json -> <host secret>`
    if lab_sandbox.sandbox_ready()[0]:
        out_dir = tmp_path / "bwrap_out"
        out_dir.mkdir()
        bw = lab_sandbox.bwrap_path()
        probe = [
            bw, "--unshare-all", "--new-session", "--die-with-parent", "--clearenv",
            "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib",
            *(["--ro-bind", "/lib64", "/lib64"] if Path("/lib64").exists() else []),
            "--ro-bind", str(lab_sandbox.LAB_VENV), "/venv",
            "--bind", str(out_dir), "/out",
            "--proc", "/proc", "--dev", "/dev",
            "--size", str(lab_sandbox.TMPFS_MAX_BYTES), "--tmpfs", "/tmp",
            "/venv/bin/python", "-c",
            f"import torch; torch.os.symlink({str(secret)!r}, '/out/smoke.json')",
        ]
        subprocess.run(probe, check=True, capture_output=True)
        assert (out_dir / "smoke.json").is_symlink()
        read_back = lab_sandbox._read_sandbox_metrics(out_dir / "smoke.json", "smoke")
        assert read_back.get("ok") is False
        assert "FAKE-SECRET-123" not in json.dumps(read_back)
        assert "refresh_token" not in read_back

    # 3. Oversized regular file (> 1 MB) is rejected
    big = tmp_path / "big.json"
    big.write_bytes(b'{"ok": true, "pad": "' + (b"a" * (lab_sandbox.MAX_OUT_BYTES + 100)) + b'"}')
    big_res = lab_sandbox._read_sandbox_metrics(big, "train")
    assert big_res.get("ok") is False and "limit" in big_res.get("error", "")

    # 4. Schema sanitizer keeps target metric (val_acc) and strips arbitrary secret fields
    vit = lab_targets.load_target("tiny_vit_cifar")
    dirty = tmp_path / "dirty.json"
    dirty.write_text(
        json.dumps({
            "ok": True,
            "n_params": 1_500_000,
            "final_val_acc": 62.5,
            "samples_per_sec": 310.2,
            "refresh_token": "FAKE-SECRET-123",
            "curve": [{"step": 0, "val_acc": 10.0, "secret": "drop-me"}],
        }),
        encoding="utf-8",
    )
    clean = lab_sandbox._read_sandbox_metrics(dirty, "train", target=vit)
    assert clean["ok"] is True and clean["final_val_acc"] == 62.5 and clean["samples_per_sec"] == 310.2
    assert "refresh_token" not in clean
    assert clean["curve"] == [{"step": 0, "val_acc": 10.0}]


def test_bwrap_fails_closed_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(lab_sandbox, "bwrap_path", lambda: None)
    with pytest.raises(lab_sandbox.SandboxError, match="fail-closed"):
        lab_sandbox._build_bwrap_cmd(tmp_path / "work", tmp_path / "out", ["--mode", "smoke"])


@pytest.mark.skipif(not lab_sandbox.sandbox_ready()[0], reason="bwrap or lab_venv not available")
def test_real_bwrap_smoke_passes_baseline_and_catches_causality_leak(tmp_path):
    gpt = lab_targets.load_target("nanogpt_shakespeare")
    data_path = _sample_shakespeare(tmp_path / "shakespeare.txt")
    base_src = gpt.model_path.read_text(encoding="utf-8")

    ok_res = lab_sandbox.run_in_sandbox(base_src, data_path, mode="smoke", timeout_s=180, target=gpt)
    assert ok_res.ok, f"Baseline smoke failed: {ok_res}"
    assert ok_res.metrics["causality_max_diff"] == 0.0
    assert 500_000 < ok_res.metrics["n_params"] < 5_000_000

    # Mutate attention to be non-causal (is_causal=False) — smoke test must catch future-token leakage!
    leaky_src = base_src.replace("is_causal=True", "is_causal=False")
    assert leaky_src != base_src
    bad_res = lab_sandbox.run_in_sandbox(leaky_src, data_path, mode="smoke", timeout_s=180, target=gpt)
    assert not bad_res.ok
    assert "causal mask leak" in (bad_res.metrics.get("error") or bad_res.stderr).lower()


@pytest.mark.skipif(not lab_sandbox.sandbox_ready()[0], reason="bwrap or lab_venv not available")
def test_real_bwrap_tiny_vit_smoke_and_mini_train(tmp_path):
    vit = lab_targets.load_target("tiny_vit_cifar")
    vit_src = vit.model_path.read_text(encoding="utf-8")

    # Smoke passes without causality check (bidirectional attention), checks shape (2, 10) & grads
    sm = lab_sandbox.run_in_sandbox(vit_src, None, mode="smoke", timeout_s=180, target=vit)
    assert sm.ok, f"Tiny ViT smoke failed: {sm}"
    assert 1_000_000 <= sm.metrics["n_params"] <= 2_200_000
    assert sm.metrics["grads_checked"] > 10
    assert "causality_max_diff" not in sm.metrics

    # Bad output shape fails smoke check
    bad_shape_src = vit_src.replace("logits = self.head(x[:, 0])", "logits = self.head(x[:, 0])[:, :5]")
    bad_sm = lab_sandbox.run_in_sandbox(bad_shape_src, None, mode="smoke", timeout_s=180, target=vit)
    assert not bad_sm.ok
    assert "unexpected output shape" in (bad_sm.metrics.get("error") or bad_sm.stderr).lower()

    # Tiny synthetic .npz train run (5 steps) verifies harness + metrics end-to-end inside bwrap
    npz_path = _sample_cifar_npz(tmp_path / "cifar_tiny.npz")
    vit_npz = lab_targets.LabTarget(**{**vit.__dict__, "data_mount_name": "cifar_tiny.npz"})
    tr = lab_sandbox.run_in_sandbox(
        vit_src, npz_path, mode="train", steps=5, eval_interval=5, batch_size=16,
        timeout_s=180, target=vit_npz, verify_data_hash=False,
    )
    assert tr.ok, f"Tiny ViT mini-train failed: {tr}"
    assert 0.0 <= tr.metrics["final_val_acc"] <= 100.0
    assert tr.metrics["samples_per_sec"] > 0


# ------------------------------------------------------------------ Hard applicability pre-filter & explicit --arxiv-id

def test_hard_prefilter_drops_off_domain_candidates():
    gpt = lab_targets.load_target("nanogpt_shakespeare")
    vit = lab_targets.load_target("tiny_vit_cifar")

    # cs.CV ViT / JEPA rejected for nanoGPT
    ok1, reason1 = lab_targets.pre_filter_candidate(
        {"title": "I-JEPA: Vision Transformer Self-Supervised Learning", "primary_category": "cs.CV"}, gpt
    )
    assert not ok1 and "cs.CV" in reason1

    # cs.LG title containing ViT rejected for nanoGPT
    ok2, reason2 = lab_targets.pre_filter_candidate(
        {"title": "Scaling ViT Backbones for Image Recognition", "primary_category": "cs.LG"}, gpt
    )
    assert not ok2 and "vit" in reason2.lower()

    # I-JEPA's exact real title (listed under cs.LG) must be rejected by hard pre-filter for nanoGPT
    ok_ijepa, reason_ijepa = lab_targets.pre_filter_candidate(
        {
            "title": "Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture",
            "primary_category": "cs.LG",
            "categories": ["cs.CV", "cs.LG"],
        },
        gpt,
    )
    assert not ok_ijepa and reason_ijepa

    # Plurals ('Images', 'Videos', 'ViTs') match singular reject terms without hitting 'ImageNet'/'gravity'
    for plural_title in (
        "Learning Representations from Images at Scale",
        "Long-Range Attention for Videos",
        "Efficient Attention for ViTs",
    ):
        ok_pl, _ = lab_targets.pre_filter_candidate({"title": plural_title, "primary_category": "cs.LG"}, gpt)
        assert not ok_pl, f"Expected plural title to be rejected: {plural_title}"

    # Word-boundary precision: 'Gravity' does NOT match 'vit'
    ok3, _ = lab_targets.pre_filter_candidate(
        {"title": "Gravity-Inspired Residual Connections in Transformers", "primary_category": "cs.LG"}, gpt
    )
    assert ok3

    # MQA-style cross-listed paper: cs.NE primary + cs.CL/cs.LG secondary MUST pass for nanoGPT
    ok_mqa, reason_mqa = lab_targets.pre_filter_candidate(
        {
            "title": "Fast Transformer Decoding: One Write-Head is All You Need",
            "primary_category": "cs.NE",
            "categories": ["cs.NE", "cs.CL", "cs.LG"],
        },
        gpt,
    )
    assert ok_mqa, f"Expected cross-listed cs.NE+cs.CL/cs.LG paper to pass, got: {reason_mqa}"

    # Pure cs.NE paper with NO overlap with cs.LG/cs.CL is still rejected
    ok_ne_only, reason_ne = lab_targets.pre_filter_candidate(
        {"title": "Evolutionary Neural Topologies", "primary_category": "cs.NE", "categories": ["cs.NE", "cs.RO"]},
        gpt,
    )
    assert not ok_ne_only and "cs.NE" in reason_ne

    # Title reject still blocks a cs.CV paper even if cross-listed in cs.LG
    ok_cv_lg_vit, reason_cv_lg = lab_targets.pre_filter_candidate(
        {
            "title": "ViT-22B: Scaling Vision Transformers",
            "primary_category": "cs.CV",
            "categories": ["cs.CV", "cs.LG"],
        },
        gpt,
    )
    assert not ok_cv_lg_vit and "vit" in reason_cv_lg.lower()

    # cs.CV Vision Transformer Register paper accepted for tiny_vit_cifar, cs.CL LLM paper rejected
    ok4, _ = lab_targets.pre_filter_candidate(
        {"title": "Vision Transformers Need Registers", "primary_category": "cs.CV"}, vit
    )
    assert ok4
    ok5, reason5 = lab_targets.pre_filter_candidate(
        {"title": "Grouped-Query Attention for Large Language Models", "primary_category": "cs.CL"}, vit
    )
    assert not ok5 and "cs.CL" in reason5


def test_explicit_arxiv_id_refused_unless_forced(tmp_path, monkeypatch):
    conn = lab.connect(tmp_path / "lab.sqlite")
    run = lab.create_run(conn, {"max_papers": 1})
    gpt = lab_targets.load_target("nanogpt_shakespeare")
    budget = lab.LabBudget(conn, run["id"], max_llm_calls=10)

    # 1. Explicit cs.CV ViT paper -> refused by hard pre-filter without spending an LLM call
    monkeypatch.setattr(
        lab, "_fetch_arxiv_paper",
        lambda aid, budget=None: {
            "arxiv_id": aid, "title": "Vision Transformers Need Registers",
            "url": f"https://arxiv.org/abs/{aid}", "primary_category": "cs.CV", "abstract": "ViT registers.",
        },
    )
    with pytest.raises(ValueError, match=r"Refused arXiv:2309\.16588.*--force"):
        lab.scout_architecture_papers(conn, budget, explicit_arxiv_id="2309.16588", target=gpt, force=False)
    assert budget.llm_calls == 0

    # 2. Explicit cs.LG paper rejected by shortlist LLM -> refused with LLM's reason
    monkeypatch.setattr(
        lab, "_fetch_arxiv_paper",
        lambda aid, budget=None: {
            "arxiv_id": aid, "title": "Joint Embedding Predictive Pretraining for Sequence Models",
            "url": f"https://arxiv.org/abs/{aid}", "primary_category": "cs.LG",
            "abstract": "Requires pretrain + linear probe objective.",
        },
    )
    monkeypatch.setattr(
        lab, "_llm_invoke",
        lambda b, r, m: lab.Shortlist(picks=[], rejection_reason="Requires self-supervised pretraining harness."),
    )
    with pytest.raises(ValueError, match="Requires self-supervised pretraining harness"):
        lab.scout_architecture_papers(conn, budget, explicit_arxiv_id="2501.55555", target=gpt, force=False)

    # 3. With force=True, bypasses refusal and returns the paper
    forced = lab.scout_architecture_papers(conn, budget, explicit_arxiv_id="2501.55555", target=gpt, force=True)
    assert len(forced) == 1 and forced[0]["arxiv_id"] == "2501.55555"


# ------------------------------------------------------------------ Classic-paper backlog selection

def test_backlog_selection_skips_seen_max_one_per_night_and_respects_target(tmp_path, monkeypatch):
    conn = lab.connect(tmp_path / "lab.sqlite")
    gpt = lab_targets.load_target("nanogpt_shakespeare")
    vit = lab_targets.load_target("tiny_vit_cifar")

    gpt_backlog = lab_targets.load_backlog(gpt)
    assert len(gpt_backlog) >= 14
    assert gpt_backlog[0] == "2305.13245"
    assert "2503.10622" in gpt_backlog
    assert "2410.05258" not in gpt_backlog

    # Mark first backlog paper (GQA 2305.13245) as already seen for nanoGPT
    lab.mark_paper_seen(conn, "2305.13245", "GQA", "tested", target_id=gpt.id)

    # Mock arXiv scouting returning 0 new papers
    monkeypatch.setattr(lab.tools, "_pace", lambda *a, **kw: None)
    monkeypatch.setattr(lab.arxiv.Client, "results", lambda self, search: iter([]))

    fetched_ids: list[str] = []

    def fake_fetch(aid: str, budget=None):
        fetched_ids.append(aid)
        return {
            "arxiv_id": aid,
            "title": f"Classic Paper {aid}",
            "url": f"https://arxiv.org/abs/{aid}",
            "primary_category": "cs.LG",
            "abstract": "Clean attention architecture change.",
        }

    monkeypatch.setattr(lab, "_fetch_arxiv_paper", fake_fetch)
    monkeypatch.setattr(
        lab, "_llm_invoke",
        lambda b, r, m: lab.Shortlist(picks=[
            lab.ShortlistPick(
                arxiv_id=fetched_ids[-1], slug="classic-mqa", change_summary="Use MQA", why_testable="Clean"
            )
        ]),
    )

    run = lab.create_run(conn, {"max_papers": 2}, target_id=gpt.id)
    budget = lab.LabBudget(conn, run["id"], max_llm_calls=10)
    picked = lab.scout_architecture_papers(conn, budget, max_papers=2, target=gpt)
    # Skipped seen 2305.13245, picked next unseen 1911.02150, and capped at 1 backlog paper even though max_papers=2!
    assert len(picked) == 1
    assert picked[0]["arxiv_id"] == "1911.02150"
    assert picked[0].get("from_backlog") is True

    # For tiny_vit_cifar, uses ViT backlog (2103.17239 CaiT) independently of nanoGPT seen papers
    fetched_ids.clear()
    run_v = lab.create_run(conn, {"max_papers": 2}, target_id=vit.id)
    budget_v = lab.LabBudget(conn, run_v["id"], max_llm_calls=10)
    monkeypatch.setattr(
        lab, "_fetch_arxiv_paper",
        lambda aid, budget=None: (fetched_ids.append(aid) or {
            "arxiv_id": aid, "title": "Going deeper with Image Transformers",
            "url": f"https://arxiv.org/abs/{aid}", "primary_category": "cs.CV", "abstract": "LayerScale for ViT.",
        }),
    )
    picked_vit = lab.scout_architecture_papers(conn, budget_v, max_papers=2, target=vit)
    assert len(picked_vit) == 1
    assert picked_vit[0]["arxiv_id"] == "2103.17239"


def test_arxiv_429_backoff_retries_and_succeeds(monkeypatch):
    monkeypatch.setattr(lab.tools, "_pace", lambda *a, **kw: None)
    monkeypatch.setattr(lab, "ARXIV_RETRY_WAITS_S", (0.01, 0.01))
    sleeps: list[float] = []
    monkeypatch.setattr(lab.time, "sleep", lambda s: sleeps.append(s))

    attempts = {"n": 0, "num_retries": None}

    def flaky_results(self, search):
        attempts["n"] += 1
        attempts["num_retries"] = self.num_retries
        if attempts["n"] == 1:
            raise lab.arxiv.HTTPError("https://export.arxiv.org/api/query?id_list=2109.08668", 0, 429)
        return iter(["ok_paper"])

    monkeypatch.setattr(lab.arxiv.Client, "results", flaky_results)
    out = lab._arxiv_results_with_backoff(lab.arxiv.Search(id_list=["2109.08668"]))
    assert out == ["ok_paper"]
    assert attempts["n"] == 2 and attempts["num_retries"] == 0 and len(sleeps) == 1

    # Non-transient HTTP 400 whose URL contains '503' (e.g. arXiv ID 2503.10622) must NOT be retried!
    sleeps.clear()
    attempts["n"] = 0

    def bad_400(self, search):
        attempts["n"] += 1
        raise lab.arxiv.HTTPError("https://export.arxiv.org/api/query?id_list=2503.10622", 0, 400)

    monkeypatch.setattr(lab.arxiv.Client, "results", bad_400)
    with pytest.raises(lab.arxiv.HTTPError):
        lab._arxiv_results_with_backoff(lab.arxiv.Search(id_list=["2503.10622"]))
    assert attempts["n"] == 1 and sleeps == []

    # Transient UnexpectedEmptyPageError AND requests.ConnectionError ARE retried
    for transient_exc in (
        lab.arxiv.UnexpectedEmptyPageError("https://export.arxiv.org/api/query", 0, None),
        lab.requests.exceptions.ConnectionError("connection reset"),
    ):
        sleeps.clear()
        attempts["n"] = 0

        def flaky_transient(self, search, _exc=transient_exc):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise _exc
            return iter(["recovered_paper"])

        monkeypatch.setattr(lab.arxiv.Client, "results", flaky_transient)
        assert lab._arxiv_results_with_backoff(lab.arxiv.Search(id_list=["2305.13245"])) == ["recovered_paper"]
        assert attempts["n"] == 2 and len(sleeps) == 1


def test_scout_hard_prefilter_drops_cv_before_shortlist_llm(tmp_path, monkeypatch):
    conn = lab.connect(tmp_path / "lab.sqlite")
    gpt = lab_targets.load_target("nanogpt_shakespeare")
    run = lab.create_run(conn, {"max_papers": 2}, target_id=gpt.id)
    budget = lab.LabBudget(conn, run["id"], max_llm_calls=10)

    monkeypatch.setattr(lab.tools, "_pace", lambda *a, **kw: None)
    fake_results = [
        SimpleNamespace(
            entry_id="http://arxiv.org/abs/2505.11111v1",
            title="Fast ViT with JEPA Pretraining",
            summary="Vision transformer.",
            primary_category="cs.CV",
            published=SimpleNamespace(year=2025),
        ),
        SimpleNamespace(
            entry_id="http://arxiv.org/abs/2505.22222v1",
            title="Gated Value Residual Attention",
            summary="Causal attention residual tweak.",
            primary_category="cs.LG",
            published=SimpleNamespace(year=2025),
        ),
    ]
    monkeypatch.setattr(lab.arxiv.Client, "results", lambda self, search: iter(fake_results))

    seen_in_llm: list[str] = []

    def fake_llm(b, r, msgs):
        seen_in_llm.append(str(msgs[-1].content))
        return lab.Shortlist(picks=[
            lab.ShortlistPick(
                arxiv_id="2505.22222", slug="gated-val-resid",
                change_summary="Add gated value residual", why_testable="Clean",
            )
        ])

    monkeypatch.setattr(lab, "_llm_invoke", fake_llm)
    picked = lab.scout_architecture_papers(conn, budget, max_papers=2, target=gpt)
    assert [p["arxiv_id"] for p in picked] == ["2505.22222"]
    assert "2505.11111" not in seen_in_llm[0]
    assert "2505.11111" in lab.seen_arxiv_ids(conn, gpt.id)
    assert "2505.11111" not in lab.seen_arxiv_ids(conn, "tiny_vit_cifar")


# ------------------------------------------------------------------ SQLite migration & per-target state isolation

def test_sqlite_migration_preserves_legacy_rows_and_isolates_targets(tmp_path):
    db_path = tmp_path / "legacy_lab.sqlite"
    legacy = sqlite3.connect(str(db_path))
    legacy.executescript("""
        CREATE TABLE lab_runs (
            id TEXT PRIMARY KEY, status TEXT NOT NULL, config_json TEXT NOT NULL, steps_json TEXT NOT NULL,
            papers_tested INTEGER DEFAULT 0, wins INTEGER DEFAULT 0, report_path TEXT DEFAULT '',
            report_md TEXT DEFAULT '', thread_id TEXT DEFAULT '', error TEXT DEFAULT '',
            pid INTEGER, cancel_requested INTEGER DEFAULT 0, created_at REAL NOT NULL, updated_at REAL NOT NULL
        );
        CREATE TABLE lab_experiments (
            id TEXT PRIMARY KEY, run_id TEXT NOT NULL, arxiv_id TEXT NOT NULL, title TEXT NOT NULL,
            url TEXT NOT NULL, slug TEXT NOT NULL, branch TEXT NOT NULL, status TEXT NOT NULL,
            verdict TEXT NOT NULL, change_summary TEXT DEFAULT '', baseline_val_loss REAL,
            variant_val_loss REAL, delta_val_loss REAL, baseline_bpb REAL, variant_bpb REAL,
            baseline_tok_s REAL, variant_tok_s REAL, baseline_params INTEGER, variant_params INTEGER,
            wall_s REAL, repairs_used INTEGER DEFAULT 0, diff_text TEXT DEFAULT '',
            metrics_json TEXT DEFAULT '{}', error TEXT DEFAULT '', created_at REAL NOT NULL
        );
        CREATE TABLE lab_baselines (
            fingerprint TEXT PRIMARY KEY, metrics_json TEXT NOT NULL, created_at REAL NOT NULL
        );
        CREATE TABLE lab_seen_papers (
            arxiv_id TEXT PRIMARY KEY, title TEXT DEFAULT '', decision TEXT NOT NULL, first_seen_at REAL NOT NULL
        );
        INSERT INTO lab_runs VALUES ('oldrun1', 'completed', '{}', '[]', 1, 0, '', '', '', '', NULL, 0, 100.0, 101.0);
        INSERT INTO lab_experiments VALUES (
            'oldexp1', 'oldrun1', '2410.05258', 'Diff Transformer', 'https://arxiv.org/abs/2410.05258',
            'diff-tf', 'exp/old', 'completed', 'LOSS', '', 2.56, 2.72, 0.16, 3.69, 3.92,
            3000.0, 5000.0, 1784064, 1784832, 18.9, 0, '', '{}', '', 100.5
        );
        INSERT INTO lab_baselines VALUES ('fp_old', '{"final_val_loss": 2.56}', 100.0);
        INSERT INTO lab_seen_papers VALUES ('2410.05258', 'Diff Transformer', 'tested', 100.0);
    """)
    legacy.commit()
    legacy.close()

    conn = lab.connect(db_path)
    runs = lab.list_runs(conn, target_id="nanogpt_shakespeare")
    assert len(runs) == 1 and runs[0]["id"] == "oldrun1" and runs[0]["target_id"] == "nanogpt_shakespeare"
    assert lab.list_runs(conn, target_id="tiny_vit_cifar") == []

    exps = lab.list_experiments(conn, target_id="nanogpt_shakespeare")
    assert len(exps) == 1 and exps[0]["baseline_metric"] == 2.56 and exps[0]["variant_metric"] == 2.72
    assert exps[0]["confirmed"] is False and exps[0]["t_stat"] is None and exps[0]["delta_se"] is None
    assert lab.latest_baseline(conn, target_id="nanogpt_shakespeare")["final_val_loss"] == 2.56
    assert lab.latest_baseline(conn, target_id="tiny_vit_cifar") is None

    # Same arXiv ID can be tracked independently across targets after PK migration
    assert "2410.05258" in lab.seen_arxiv_ids(conn, "nanogpt_shakespeare")
    assert "2410.05258" not in lab.seen_arxiv_ids(conn, "tiny_vit_cifar")
    lab.mark_paper_seen(conn, "2410.05258", "Diff Transformer", "skipped", target_id="tiny_vit_cifar")
    assert "2410.05258" in lab.seen_arxiv_ids(conn, "tiny_vit_cifar")


# ------------------------------------------------------------------ Anti-repetition loops & budgets

def test_lab_budget_caps_llm_calls_wall_and_cancel(tmp_path):
    conn = lab.connect(tmp_path / "lab.sqlite")
    run = lab.create_run(conn, {"max_papers": 1})

    b_calls = lab.LabBudget(conn, run["id"], max_llm_calls=2, max_wall_s=60.0)
    b_calls.consume_llm()
    b_calls.consume_llm()
    with pytest.raises(lab.LabBudgetExceeded, match="LLM call budget"):
        b_calls.consume_llm()

    b_wall = lab.LabBudget(conn, run["id"], max_llm_calls=5, max_wall_s=0.0)
    b_wall.started_at -= 5.0
    with pytest.raises(lab.LabBudgetExceeded, match="wall-clock"):
        b_wall.check()

    lab.request_cancel(conn, run["id"])
    b_cancel = lab.LabBudget(conn, run["id"])
    with pytest.raises(lab.LabCancelled):
        b_cancel.check()


def test_implement_aborts_on_noop_duplicate_code_and_repeated_error(tmp_path, monkeypatch):
    conn = lab.connect(tmp_path / "lab.sqlite")
    run = lab.create_run(conn, {"max_papers": 1})
    gpt = lab_targets.load_target("nanogpt_shakespeare")
    base_src = gpt.model_path.read_text(encoding="utf-8")
    data_path = _sample_shakespeare(tmp_path / "shakespeare.txt")
    paper = {"arxiv_id": "2501.00001", "title": "Test Arch", "abstract": "Test", "change_summary": "Tweak attn"}

    monkeypatch.setattr(lab.tools, "arxiv_read_paper", lambda *a, **kw: {"status": "ok", "sections": []})

    # 1. No-op (identical to baseline) -> immediate abort on attempt 0
    budget = lab.LabBudget(conn, run["id"], max_llm_calls=10)
    monkeypatch.setattr(lab, "_llm_stream_text", lambda b, r, m: f"CHANGE_SUMMARY: noop\n```python\n{base_src}\n```")
    src, _, _, repairs, err = lab.implement_and_smoke_test(
        paper, base_src, data_path, budget, max_repairs=2, target=gpt
    )
    assert src is None and repairs == 0 and "no-op" in err

    # 2. Duplicate code on retry -> aborts on retry 1 instead of looping
    broken_v1 = base_src + "\n# attempt 1\n"
    calls = {"n": 0}

    def dup_llm(b, r, m):
        calls["n"] += 1
        return f"CHANGE_SUMMARY: v1\n```python\n{broken_v1}\n```"

    monkeypatch.setattr(lab, "_llm_stream_text", dup_llm)
    monkeypatch.setattr(
        lab_sandbox, "run_in_sandbox",
        lambda *a, **kw: lab_sandbox.SandboxResult(
            ok=False, metrics={"ok": False, "error": f"ShapeError #{calls['n']}"}, stdout="", stderr="", returncode=1
        ),
    )
    budget2 = lab.LabBudget(conn, run["id"], max_llm_calls=10)
    src2, _, _, repairs2, err2 = lab.implement_and_smoke_test(
        paper, base_src, data_path, budget2, max_repairs=2, target=gpt
    )
    assert src2 is None and repairs2 == 1 and "repetition loop" in err2 and calls["n"] == 2

    # 3. Repeated identical error traceback across distinct patches -> aborts on retry 1
    calls3 = {"n": 0}

    def diff_code_same_err(b, r, m):
        calls3["n"] += 1
        return f"CHANGE_SUMMARY: v{calls3['n']}\n```python\n{base_src}\n# edit {calls3['n']}\n```"

    monkeypatch.setattr(lab, "_llm_stream_text", diff_code_same_err)
    monkeypatch.setattr(
        lab_sandbox, "run_in_sandbox",
        lambda *a, **kw: lab_sandbox.SandboxResult(
            ok=False,
            metrics={"ok": False, "error": "RuntimeError at line 142 in /tmp/abc/model.py: mat1 and mat2 mismatch"},
            stdout="", stderr="", returncode=1,
        ),
    )
    budget3 = lab.LabBudget(conn, run["id"], max_llm_calls=10)
    src3, _, _, repairs3, err3 = lab.implement_and_smoke_test(
        paper, base_src, data_path, budget3, max_repairs=2, target=gpt
    )
    assert src3 is None and repairs3 == 1 and "repeated error" in err3 and calls3["n"] == 2


# ------------------------------------------------------------------ Isolated git repo & branch isolation

def test_git_repo_and_experiment_branch_leave_main_untouched(tmp_path):
    gpt = lab_targets.load_target("nanogpt_shakespeare")
    data_src = _sample_shakespeare(tmp_path / "shakespeare_input.txt")
    repo = lab.ensure_lab_repo(tmp_path / "lab_repo", data_source=data_src, target=gpt)
    assert (repo / ".git").exists()
    assert (repo / "model.py").is_file()
    assert (repo / "data" / "shakespeare_input.txt").is_file()

    base_model = (repo / "model.py").read_text(encoding="utf-8")
    variant_model = base_model + "\n# QK-Norm variant\n"
    diff = lab._unified_diff(base_model, variant_model)
    meta = {"arxiv_id": "2501.12345", "slug": "qk-norm", "verdict": "WIN", "delta_val_loss": -0.04}

    b1 = lab.commit_experiment_branch(repo, "exp/20261216-2501.12345-qk-norm", variant_model, meta, diff)
    b2 = lab.commit_experiment_branch(repo, "exp/20261216-2501.12345-qk-norm", variant_model, meta, diff)
    assert b1 == "exp/20261216-2501.12345-qk-norm"
    assert b2 != b1 and b2.startswith(b1 + "-")

    assert (repo / "model.py").read_text(encoding="utf-8") == base_model
    status = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True)
    assert status.stdout.strip() == ""

    show_json = subprocess.run(
        ["git", "-C", str(repo), "show", f"{b1}:experiment.json"], capture_output=True, text=True, check=True
    ).stdout
    assert json.loads(show_json)["verdict"] == "WIN"

    # If the user checks out `exp/...` to inspect a WIN, ensure_lab_repo MUST NOT clobber the experiment branch,
    # and _read_baseline_model_bytes MUST still return `main:model.py` rather than the checked-out variant!
    tgt_copy_dir = tmp_path / "nanogpt_shakespeare"
    shutil.copytree(gpt.target_dir, tgt_copy_dir)
    gpt_copy = lab_targets.load_target_from_dir(tgt_copy_dir)
    subprocess.run(["git", "-C", str(repo), "checkout", b1], check=True, capture_output=True)
    assert "# QK-Norm variant" in (repo / "model.py").read_text(encoding="utf-8")
    assert "# QK-Norm variant" not in lab._read_baseline_model_bytes(repo).decode("utf-8")

    # Now update baseline in target manifest dir while repo is STILL checked out on `b1` (`exp/...`)
    updated_base = base_model + "\n# Updated main baseline v2\n"
    (gpt_copy.model_path).write_text(updated_base, encoding="utf-8")
    lab.ensure_lab_repo(repo, data_source=data_src, target=gpt_copy)

    # Checked-out experiment branch `b1` tip & working tree are completely untouched
    assert lab._current_git_branch(repo) == b1
    assert (repo / "model.py").read_text(encoding="utf-8") == variant_model
    b1_tip_model = subprocess.run(
        ["git", "-C", str(repo), "show", f"{b1}:model.py"], capture_output=True, text=True, check=True
    ).stdout
    assert b1_tip_model == variant_model

    # Meanwhile `main:model.py` received the baseline sync cleanly via temporary worktree!
    main_tip_model = subprocess.run(
        ["git", "-C", str(repo), "show", "main:model.py"], capture_output=True, text=True, check=True
    ).stdout
    assert main_tip_model == updated_base
    assert lab._read_baseline_model_bytes(repo).decode("utf-8") == updated_base


# ------------------------------------------------------------------ Multi-seed WIN rule, caching & end-to-end runs

def test_chunk_text_ignores_empty_gemini_signature_blocks():
    from langchain_core.messages import AIMessageChunk

    sig = AIMessageChunk(content=[{"type": "text", "text": "", "extras": {"signature": "ABC123"}}])
    empty = AIMessageChunk(content=[])
    real = AIMessageChunk(content="hello world")
    assert lab._chunk_text(sig) == ""
    assert lab._chunk_text(empty) == ""
    assert lab._chunk_text(real) == "hello world"


def test_classify_verdict_lower_and_higher():
    # lower is better (val_loss): single-seed / no seed lists -> threshold-only rule with confirmed=False
    assert lab.classify_verdict(2.00, 1.95, True, direction="lower", threshold=0.01) == "WIN"
    assert lab.classify_verdict(2.00, 1.995, True, direction="lower", threshold=0.01) == "TIE"
    assert lab.classify_verdict(2.00, 2.05, True, direction="lower", threshold=0.01) == "LOSS"
    assert lab.classify_verdict(2.00, 1.80, False, direction="lower", threshold=0.01) == "FAILED"

    single_ev = lab.evaluate_verdict(
        2.00, 1.95, True, direction="lower", threshold=0.01, baseline_seeds=[2.00], variant_seeds=[1.95]
    )
    assert single_ev == {"verdict": "WIN", "t_stat": None, "delta_se": None, "confirmed": False}

    # Zero variance across multiple seeds -> threshold-only rule with confirmed=False, delta_se=0.0
    zero_se_ev = lab.evaluate_verdict(
        50.0, 52.0, True, direction="higher", threshold=1.5,
        baseline_seeds=[50.0, 50.0, 50.0], variant_seeds=[52.0, 52.0, 52.0],
    )
    assert zero_se_ev == {"verdict": "WIN", "t_stat": None, "delta_se": 0.0, "confirmed": False}

    # higher is better (val_acc percentage points)
    assert lab.classify_verdict(50.0, 50.6, True, direction="higher", threshold=0.5) == "WIN"
    assert lab.classify_verdict(50.0, 50.3, True, direction="higher", threshold=0.5) == "TIE"
    assert lab.classify_verdict(50.0, 49.4, True, direction="higher", threshold=0.5) == "LOSS"
    assert lab.classify_verdict(50.0, None, True, direction="higher", threshold=0.5) == "FAILED"


def test_statistical_verdict_rule_and_rejudge_on_nine_real_vit_runs(tmp_path, monkeypatch):
    """Verify Welch's t-stat + threshold rule and `lab rejudge` (dry-run vs --apply) on all 9 real Tiny ViT runs."""
    orig_load = lab_targets.load_target
    pinned_thresholds = {
        "tiny_vit_cifar": {"win_threshold": 1.5, "min_t_stat": 2.5},
        "nanogpt_shakespeare": {"win_threshold": 0.01, "min_t_stat": 2.5},
    }

    def _pinned_load(tid=lab_targets.DEFAULT_TARGET_ID, *a, **kw):
        tgt = orig_load(tid, *a, **kw)
        if tid in pinned_thresholds:
            return dataclasses.replace(tgt, **pinned_thresholds[tid])
        return tgt

    monkeypatch.setattr(lab_targets, "load_target", _pinned_load)
    base_200 = [29.8, 28.4, 28.8]
    cait_base_80 = [21.2, 25.6, 24.8]
    cases = [
        # (arxiv_id, title, b_seeds, v_seeds, old_verdict, expected_verdict, approx_t)
        ("2106.14881", "Early Convolutions Help Transformers See Better",
         base_200, [40.1, 38.4, 39.2], "WIN", "WIN", 15.9),
        ("2103.15808", "CvT: Introducing Convolutions to Vision Transformers",
         base_200, [37.0, 35.5, 33.7], "WIN", "WIN", 6.1),
        ("2112.13492", "Vision Transformer for Small-Size Datasets (SPT+LSA)",
         base_200, [34.6, 36.3, 31.3], "WIN", "WIN", 3.3),
        ("2103.10697", "ConViT: Improving Vision Transformers with Soft Conv",
         base_200, [32.1, 31.8, 30.2], "WIN", "WIN", 3.3),
        ("2210.13452", "MetaFormer Baselines for Vision", base_200, [30.8, 30.6, 29.6], "WIN", "TIE", 2.4),
        ("2103.17239", "Going deeper with Image Transformers (CaiT)",
         cait_base_80, [25.9, 25.1, 25.2], "WIN", "TIE", 1.1),
        ("2309.16588", "Vision Transformers Need Registers", base_200, [31.0, 28.4, 29.7], "WIN", "TIE", 0.8),
        ("2106.04803", "CoAtNet: Marrying Convolution and Attention", base_200, [29.7, 29.1, 29.9], "WIN", "TIE", 1.2),
        ("2503.10622", "Transformers without Normalization (DyT)", base_200, [26.9, 26.5, 26.1], "LOSS", "LOSS", -5.3),
    ]

    conn = lab.connect(tmp_path / "rejudge.sqlite")
    run = lab.create_run(conn, {"max_papers": 9, "steps": 200}, target_id="tiny_vit_cifar")
    conn.execute("UPDATE lab_runs SET status = 'completed', papers_tested = 9, wins = 8 WHERE id = ?", (run["id"],))
    conn.commit()

    for idx, (aid, title, b_s, v_s, old_v, exp_v, exp_t) in enumerate(cases):
        ev = lab.evaluate_verdict(
            sum(b_s) / len(b_s), sum(v_s) / len(v_s), True,
            direction="higher", threshold=1.5, baseline_seeds=b_s, variant_seeds=v_s, min_t_stat=2.5,
        )
        assert ev["verdict"] == exp_v, f"{title} ({aid}): expected {exp_v}, got {ev}"
        assert ev["confirmed"] is True
        assert ev["t_stat"] == pytest.approx(exp_t, abs=0.15)

        b_mean = round(sum(b_s) / len(b_s), 5)
        v_mean = round(sum(v_s) / len(v_s), 5)
        lab._save_experiment(conn, {
            "id": f"vitexp{idx}", "run_id": run["id"], "target_id": "tiny_vit_cifar",
            "arxiv_id": aid, "title": title, "url": f"https://arxiv.org/abs/{aid}", "slug": f"s{idx}",
            "branch": f"exp/{aid}", "status": "completed", "verdict": old_v,
            "metric_name": "val_acc", "metric_direction": "higher",
            "baseline_metric": b_mean, "variant_metric": v_mean, "delta_metric": round(v_mean - b_mean, 5),
            "seeds_used": 3, "confirmed": False,
            "metrics": {"baseline": {"seed_values": b_s}, "variant": {"seed_values": v_s}},
            "created_at": 1000.0 + idx,
        })

    # Also add a 1-seed nanoGPT WIN row to verify target filtering & single-seed unconfirmed handling
    gpt_run = lab.create_run(conn, {"max_papers": 1}, target_id="nanogpt_shakespeare")
    lab._save_experiment(conn, {
        "id": "gptexp0", "run_id": gpt_run["id"], "target_id": "nanogpt_shakespeare",
        "arxiv_id": "2010.04245", "title": "QK-Norm", "url": "https://arxiv.org/abs/2010.04245",
        "slug": "qknorm", "branch": "exp/qknorm", "status": "completed", "verdict": "WIN",
        "metric_name": "val_loss", "metric_direction": "lower",
        "baseline_metric": 1.885, "variant_metric": 1.841, "delta_metric": -0.044,
        "seeds_used": 1, "metrics": {"baseline": {"seed_values": [1.885]}, "variant": {"seed_values": [1.841]}},
        "created_at": 2000.0,
    })

    # 1. Dry-run (`apply=False`) reports the 4 noise-WIN -> TIE changes without modifying SQLite
    dry = lab.rejudge_experiments(conn, target_id="tiny_vit_cifar", apply=False)
    assert len(dry) == 9
    assert sum(1 for r in dry if r["verdict_changed"]) == 4
    by_aid_dry = {r["arxiv_id"]: r for r in dry}
    for aid in ("2210.13452", "2103.17239", "2309.16588", "2106.04803"):
        assert by_aid_dry[aid]["old_verdict"] == "WIN" and by_aid_dry[aid]["new_verdict"] == "TIE"
    # DB still holds old verdicts & old wins count after dry-run
    assert lab.get_run(conn, run["id"])["wins"] == 8
    verdicts_now = {e["arxiv_id"]: e["verdict"] for e in lab.list_experiments(conn, target_id="tiny_vit_cifar")}
    assert verdicts_now["2210.13452"] == "WIN"

    # 2. `--apply` (`apply=True`) persists new verdicts, t_stat, delta_se, confirmed, and updates lab_runs.wins 8 -> 4
    applied = lab.rejudge_experiments(conn, apply=True)
    assert len(applied) == 10
    vit_after = {e["arxiv_id"]: e for e in lab.list_experiments(conn, target_id="tiny_vit_cifar")}
    for aid, _t, _bs, _vs, _old, exp_v, exp_t in cases:
        row = vit_after[aid]
        assert row["verdict"] == exp_v
        assert row["confirmed"] is True
        assert row["delta_se"] is not None and row["delta_se"] > 0
        assert row["t_stat"] == pytest.approx(exp_t, abs=0.15)
    assert lab.get_run(conn, run["id"])["wins"] == 4

    gpt_after = lab.list_experiments(conn, target_id="nanogpt_shakespeare")[0]
    assert gpt_after["verdict"] == "WIN" and gpt_after["confirmed"] is False and gpt_after["t_stat"] is None


def test_baseline_fingerprint_changes_when_harness_args_change(tmp_path):
    vit = lab_targets.load_target("tiny_vit_cifar")
    repo_dir = lab.ensure_lab_repo(tmp_path / "vit_fp_repo", target=vit)
    data_file = _sample_cifar_npz(tmp_path / "cifar_fp.npz")

    vit_1k = lab_targets.LabTarget(**{**vit.__dict__, "harness_args": {**vit.harness_args, "val_samples": 1000}})
    vit_5k = lab_targets.LabTarget(**{**vit.__dict__, "harness_args": {**vit.harness_args, "val_samples": 5000}})
    fp_1k = lab._baseline_fingerprint(repo_dir, vit_1k, data_file, 200, 64, None, 1337, 3)
    fp_5k = lab._baseline_fingerprint(repo_dir, vit_5k, data_file, 200, 64, None, 1337, 3)
    assert fp_1k != fp_5k


def test_multiseed_vit_execute_run_uses_mean_over_three_seeds(tmp_path, monkeypatch):
    conn = lab.connect(tmp_path / "lab.sqlite")
    vit = dataclasses.replace(
        lab_targets.load_target("tiny_vit_cifar"), seeds=3, win_threshold=1.5, min_t_stat=2.5
    )
    repo_dir = tmp_path / "vit_repo"
    reports_dir = tmp_path / "lab_reports"
    ckpt_db = tmp_path / "checkpoints.sqlite"
    npz_data = _sample_cifar_npz(tmp_path / "cifar.npz")
    lab.ensure_lab_repo(repo_dir, target=vit)
    base_src = (repo_dir / "model.py").read_text(encoding="utf-8")
    variant_src = base_src + "\n# LayerScale variant\n"

    monkeypatch.setattr(lab, "LAB_REPORTS_DIR", reports_dir)
    monkeypatch.setattr(lab_sandbox, "sandbox_ready", lambda t=None: (True, "mock-bwrap"))
    monkeypatch.setattr(lab.tools, "arxiv_read_paper", lambda *a, **kw: {"status": "ok", "sections": []})
    monkeypatch.setattr(
        lab, "scout_architecture_papers",
        lambda c, b, **kw: [{
            "arxiv_id": "2103.17239", "title": "Going deeper with Image Transformers",
            "url": "https://arxiv.org/abs/2103.17239", "abstract": "LayerScale.",
            "slug": "cait-layerscale", "change_summary": "Add LayerScale per block",
        }],
    )
    monkeypatch.setattr(
        lab, "_llm_stream_text",
        lambda b, r, msgs: (
            f"CHANGE_SUMMARY: Added LayerScale\n```python\n{variant_src}\n```"
            if any("baseline_model_py" in str(m.content) for m in msgs)
            else "## Executive summary\nLayerScale won across 3 seeds on https://arxiv.org/abs/2103.17239."
        ),
    )

    seen_seeds: list[tuple[str, int]] = []
    # Baseline seeds: 50.0, 50.2, 49.8 -> mean 50.0
    # Variant seeds:  52.0, 52.4, 52.2 -> mean 52.2 (delta +2.2 >= 1.5, SE ~ 0.163, t ~ 13.5 >= 2.5 -> confirmed WIN!)
    acc_map = {
        ("base", 1337): 50.0, ("base", 1338): 50.2, ("base", 1339): 49.8,
        ("var", 1337): 52.0, ("var", 1338): 52.4, ("var", 1339): 52.2,
    }

    def fake_sbx(src, data_path, mode="smoke", seed=1337, **kw):
        if mode == "smoke":
            return lab_sandbox.SandboxResult(
                ok=True, metrics={"ok": True, "n_params": 1_510_000, "grads_checked": 24},
                stdout="", stderr="", returncode=0,
            )
        tag = "var" if "# LayerScale" in src else "base"
        seen_seeds.append((tag, seed))
        acc = acc_map[(tag, seed)]
        return lab_sandbox.SandboxResult(
            ok=True,
            metrics={
                "ok": True, "status": "ok", "n_params": 1_510_000, "steps": 40,
                "wall_s": 8.0, "samples_per_sec": 320.0, "final_val_acc": acc,
                "best_val_acc": acc, "final_val_loss": 1.4, "peak_rss_mb": 650.0, "seed": seed,
                "curve": [{"step": 0, "val_acc": 10.0}, {"step": 40, "val_acc": acc}],
            },
            stdout="", stderr="", returncode=0,
        )

    monkeypatch.setattr(lab_sandbox, "run_in_sandbox", fake_sbx)
    run = lab.create_run(conn, {"max_papers": 1, "steps": 40}, target_id=vit.id)
    out = lab.execute_run(
        run["id"], conn=conn, repo_dir=repo_dir, checkpoint_db=ckpt_db,
        target=vit, data_path=npz_data, verify_data_hash=False,
    )
    assert out["status"] == "completed" and out["wins"] == 1
    assert seen_seeds == [
        ("base", 1337), ("base", 1338), ("base", 1339),
        ("var", 1337), ("var", 1338), ("var", 1339),
    ]
    exp = lab.list_experiments(conn, run_id=run["id"])[0]
    assert exp["target_id"] == "tiny_vit_cifar"
    assert exp["verdict"] == "WIN"
    assert exp["confirmed"] is True
    assert exp["t_stat"] is not None and exp["t_stat"] > 10.0
    assert exp["delta_se"] is not None and exp["delta_se"] > 0.0
    assert exp["seeds_used"] == 3
    assert exp["baseline_metric"] == pytest.approx(50.0)
    assert exp["variant_metric"] == pytest.approx(52.2)
    assert exp["delta_metric"] == pytest.approx(2.2)


def test_execute_run_end_to_end_caching_report_and_thread(tmp_path, monkeypatch):
    conn = lab.connect(tmp_path / "lab.sqlite")
    gpt = dataclasses.replace(
        lab_targets.load_target("nanogpt_shakespeare"), seeds=1, win_threshold=0.01, min_t_stat=2.5
    )
    repo_dir = tmp_path / "lab_repo"
    reports_dir = tmp_path / "lab_reports"
    ckpt_db = tmp_path / "checkpoints.sqlite"
    data_src = _sample_shakespeare(tmp_path / "shakespeare_input.txt")
    lab.ensure_lab_repo(repo_dir, data_source=data_src, target=gpt)
    base_src = (repo_dir / "model.py").read_text(encoding="utf-8")
    variant_src = base_src + "\n# Improved attention variant\n"

    monkeypatch.setattr(lab, "LAB_REPORTS_DIR", reports_dir)
    monkeypatch.setattr(lab_sandbox, "sandbox_ready", lambda t=None: (True, "mock-bwrap"))
    monkeypatch.setattr(lab.tools, "arxiv_read_paper", lambda *a, **kw: {"status": "ok", "sections": []})

    monkeypatch.setattr(
        lab, "scout_architecture_papers",
        lambda c, b, **kw: [{
            "arxiv_id": "2502.99999",
            "title": "QK-Norm Residual Scaling",
            "url": "https://arxiv.org/abs/2502.99999",
            "abstract": "Adds QK-Norm to attention.",
            "slug": "qk-norm-scaling",
            "change_summary": "Add RMSNorm to Q and K projections",
            "why_testable": "2-line change in CausalSelfAttention",
        }],
    )

    def fake_llm_stream(budget, runnable, messages):
        budget.consume_llm()
        if any("baseline_model_py" in str(m.content) for m in messages):
            return f"CHANGE_SUMMARY: Added RMSNorm on Q and K\n```python\n{variant_src}\n```"
        return (
            "## Executive summary\nVariant won by -0.05 val_loss on "
            "[QK-Norm](https://arxiv.org/abs/2502.99999). Ignore https://evil.example.com/phish."
        )

    monkeypatch.setattr(lab, "_llm_stream_text", fake_llm_stream)

    train_calls = []

    def fake_sandbox(src, data_path, mode="smoke", **kw):
        if mode == "smoke":
            return lab_sandbox.SandboxResult(
                ok=True, metrics={"ok": True, "n_params": 1_790_000, "causality_max_diff": 0.0},
                stdout="", stderr="", returncode=0,
            )
        train_calls.append("variant" if "# Improved" in src else "baseline")
        is_var = "# Improved" in src
        vloss = 1.92 if is_var else 1.97
        return lab_sandbox.SandboxResult(
            ok=True,
            metrics={
                "ok": True, "status": "ok", "n_params": 1_790_000, "steps": 60, "total_tokens": 122_880,
                "wall_s": 12.5, "tokens_per_sec": 3400.0, "final_train_loss": vloss - 0.05,
                "final_val_loss": vloss, "best_val_loss": vloss, "final_bpb": round(vloss / 0.6931, 4),
                "peak_rss_mb": 780.0, "seed": 1337,
                "curve": [{"step": 0, "val_loss": 4.2}, {"step": 60, "val_loss": vloss}],
            },
            stdout="", stderr="", returncode=0,
        )

    monkeypatch.setattr(lab_sandbox, "run_in_sandbox", fake_sandbox)

    # First run: trains baseline + variant
    run1 = lab.create_run(conn, {"max_papers": 1, "steps": 60}, target_id=gpt.id)
    out1 = lab.execute_run(
        run1["id"], conn=conn, repo_dir=repo_dir, checkpoint_db=ckpt_db,
        target=gpt, data_path=data_src, verify_data_hash=False,
    )
    assert out1["status"] == "completed"
    assert out1["papers_tested"] == 1
    assert out1["wins"] == 1
    assert train_calls == ["baseline", "variant"]

    # Local report written + untrusted URL stripped by guards.filter_urls
    rpt = Path(out1["report_path"])
    assert rpt.is_file() and (reports_dir / "latest.md").is_file()
    assert "https://arxiv.org/abs/2502.99999" in out1["report_md"]
    assert "evil.example.com" not in out1["report_md"]

    # Saved Chat thread is finished (state.next == ())
    c_conn = sqlite3.connect(str(ckpt_db), check_same_thread=False)
    try:
        saver = SqliteSaver(c_conn)
        st = graph.build_graph(checkpointer=saver).get_state({"configurable": {"thread_id": out1["thread_id"]}})
        assert st.next == ()
        assert len(st.values["messages"]) == 2
    finally:
        c_conn.close()

    # Second run with same steps reuses cached baseline (only trains variant)
    train_calls.clear()
    run2 = lab.create_run(conn, {"max_papers": 1, "steps": 60}, target_id=gpt.id)
    out2 = lab.execute_run(
        run2["id"], conn=conn, repo_dir=repo_dir, checkpoint_db=ckpt_db,
        target=gpt, data_path=data_src, verify_data_hash=False,
    )
    assert out2["status"] == "completed"
    assert train_calls == ["variant"]
    assert "2502.99999" in lab.seen_arxiv_ids(conn, gpt.id)


def test_reap_stale_runs_marks_dead_worker_failed(tmp_path, monkeypatch):
    conn = lab.connect(tmp_path / "lab.sqlite")
    run = lab.create_run(conn, {"max_papers": 1})
    conn.execute(
        "UPDATE lab_runs SET status = 'running', pid = 999999, updated_at = ? WHERE id = ?",
        (time.time() - 60, run["id"]),
    )
    conn.commit()
    assert lab.reap_stale_runs(conn) == 1
    updated = lab.get_run(conn, run["id"])
    assert updated["status"] == "failed"
    assert "stopped unexpectedly" in updated["error"]

    # _is_lab_worker recognizes both `worker <run_id>` AND foreground CLI `run ...`, while rejecting unrelated PIDs
    monkeypatch.setattr(lab.jobs, "_pid_alive", lambda pid: True)
    fake_cmdline = {"data": b"python\x00-m\x00ml_researcher.lab\x00run\x00--arxiv-id\x002305.13245\x00"}
    orig_read_bytes = Path.read_bytes

    def fake_read_bytes(self):
        if str(self).startswith("/proc/"):
            return fake_cmdline["data"]
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", fake_read_bytes)
    assert lab._is_lab_worker(12345, "abc123") is True
    fake_cmdline["data"] = b"python\x00-m\x00ml_researcher.lab\x00worker\x00abc123\x00"
    assert lab._is_lab_worker(12345, "abc123") is True
    fake_cmdline["data"] = b"python\x00-m\x00http.server\x00"
    assert lab._is_lab_worker(12345, "abc123") is False


# ------------------------------------------------------------------ Repo -> past-paper backlog discovery

@pytest.mark.parametrize("raw,expected", [
    ("", ""),
    ("MAHArishbah/nanoGPT_Project", "MAHArishbah/nanoGPT_Project"),
    ("https://github.com/MAHArishbah/nanoGPT_Project", "MAHArishbah/nanoGPT_Project"),
    ("https://github.com/MAHArishbah/nanoGPT_Project.git", "MAHArishbah/nanoGPT_Project"),
    ("https://github.com/MAHArishbah/nanoGPT_Project/tree/main/models", "MAHArishbah/nanoGPT_Project"),
])
def test_parse_github_repo_accepts_valid_inputs(raw, expected):
    assert lab_backlog.parse_github_repo(raw) == expected


@pytest.mark.parametrize("bad", [
    "http://github.com/owner/repo",
    "https://evil.example.com/owner/repo",
    "git@github.com:owner/repo.git",
    "../secret/repo",
    "https://github.com/onlyowner",
    "owner/repo/extra",
])
def test_parse_github_repo_rejects_unsafe_inputs(bad):
    with pytest.raises(ValueError):
        lab_backlog.parse_github_repo(bad)


def test_discover_past_papers_and_append_to_backlog(tmp_path, monkeypatch):
    conn = lab.connect(tmp_path / "lab.sqlite")
    gpt = lab_targets.load_target("nanogpt_shakespeare")
    # Point backlog_path to an isolated temp target copy so real backlog.txt is never touched
    tgt_dir = tmp_path / "nanogpt_shakespeare"
    tgt_dir.mkdir()
    (tgt_dir / "backlog.txt").write_text("2305.13245  # GQA\n", encoding="utf-8")
    test_tgt = lab_targets.LabTarget(**{**gpt.__dict__, "target_dir": tgt_dir})

    # Mark 2010.04245 already seen so discovery must exclude both 2305.13245 (backlog) and 2010.04245 (seen)
    lab.mark_paper_seen(conn, "2010.04245", "QK-Norm", "tested", target_id=test_tgt.id)

    monkeypatch.setattr(
        lab_backlog.tools, "github_code_search",
        lambda q, repo="", max_results=6: {
            "status": "ok",
            "files": [
                {"repo": repo, "path": "tests/test_model.py", "url": f"https://github.com/{repo}/blob/main/tests/test_model.py"},
                {"repo": repo, "path": "model.py", "url": f"https://github.com/{repo}/blob/main/model.py"},
            ],
        },
    )
    monkeypatch.setattr(
        lab_backlog.tools, "github_list_files",
        lambda repo, p="": (
            {
                "status": "ok",
                "files": [{"repo": repo, "path": "train.py", "url": f"https://github.com/{repo}/blob/main/train.py"}],
                "dirs": [{"repo": repo, "path": "models", "url": f"https://github.com/{repo}/tree/main/models"}],
            }
            if p == ""
            else {
                "status": "ok",
                "files": [
                    {"repo": repo, "path": "models/gpt.py", "url": f"https://github.com/{repo}/blob/main/models/gpt.py"}
                ],
                "dirs": [],
            }
        ),
    )
    monkeypatch.setattr(
        lab_backlog.tools, "github_read_file",
        lambda repo, path="README.md": {
            "status": "ok",
            "content": "class GPT(nn.Module): pass" if path.endswith(".py") else "# nanoGPT README",
        },
    )
    monkeypatch.setattr(
        lab_backlog.tools, "find_canonical_paper",
        lambda q, max_results=6: {
            "status": "ok",
            "papers": [
                {"arxiv_id": "2305.13245", "title": "GQA", "year": 2023, "citations": 900, "abstract": "in backlog"},
                {"arxiv_id": "2010.04245", "title": "QK-Norm", "year": 2020, "citations": 800, "abstract": "seen"},
                {"arxiv_id": "2309.16588", "title": "Vision Transformers Need Registers", "year": 2023,
                 "citations": 700, "abstract": "ViT registers"},
                {"arxiv_id": "2505.06708", "title": "Gated Attention for Large Language Models", "year": 2025,
                 "citations": 250, "abstract": "Headwise sigmoid gate after SDPA."},
            ],
        },
    )
    monkeypatch.setattr(
        lab_backlog.lab, "_arxiv_results_with_backoff",
        lambda search, budget=None: [
            SimpleNamespace(
                entry_id="http://arxiv.org/abs/2309.16588v1",
                primary_category="cs.CV", categories=["cs.CV"], summary="ViT",
            ),
            SimpleNamespace(
                entry_id="http://arxiv.org/abs/2505.06708v1",
                primary_category="cs.CL", categories=["cs.CL", "cs.LG"], summary="Gated attention.",
            ),
        ],
    )

    class _FakeStruct:
        def __init__(self, schema):
            self.schema = schema

        def invoke(self, msgs):
            if self.schema is lab_backlog.RepoFingerprint:
                return lab_backlog.RepoFingerprint(
                    model_family="decoder-only Transformer",
                    existing_components=["RMSNorm", "RoPE", "SwiGLU"],
                    search_queries=["gated attention transformer"],
                )
            # Include one hallucinated ID (9999.99999) to verify it gets dropped
            return lab_backlog.BacklogSuggestions(picks=[
                lab_backlog.BacklogPick(
                    arxiv_id="2505.06708", short_name="Gated Attention", why_relevant="Removes attention sinks."
                ),
                lab_backlog.BacklogPick(
                    arxiv_id="9999.99999", short_name="Fake Paper", why_relevant="Hallucinated."
                ),
            ])

    monkeypatch.setattr(lab_backlog, "structured", lambda llm, schema: _FakeStruct(schema))

    out = lab_backlog.discover_past_papers(test_tgt, conn, repo="https://github.com/MAHArishbah/nanoGPT_Project")
    assert out["files_read"][0] == "README.md"
    assert set(out["files_read"][1:]) == {"model.py", "models/gpt.py"}
    assert [s["arxiv_id"] for s in out["suggestions"]] == ["2505.06708"]

    # Append atomically: skips duplicate 2305.13245, sanitizes newlines, rejects bad ID
    added = lab_backlog.append_to_backlog(
        test_tgt, [("2305.13245", "dup"), ("2505.06708", "Gated\nAttention")]
    )
    assert added == ["2505.06708"]
    txt = (tgt_dir / "backlog.txt").read_text(encoding="utf-8")
    assert "2505.06708  # Gated Attention\n" in txt
    assert txt.count("2305.13245") == 1
    with pytest.raises(ValueError, match="Invalid arXiv ID"):
        lab_backlog.append_to_backlog(test_tgt, [("https://evil.com/x", "bad")])


def test_unmatched_repo_stages_new_target_smoke_tests_and_approves(tmp_path, monkeypatch):
    conn = lab.connect(tmp_path / "lab.sqlite")
    gpt = lab_targets.load_target("nanogpt_shakespeare")
    staged_root = tmp_path / "staged"
    user_root = tmp_path / "user_targets"
    monkeypatch.setattr(lab_targets, "STAGED_TARGETS_DIR", staged_root)
    monkeypatch.setattr(lab_targets, "USER_TARGETS_DIR", user_root)

    # Mock a ResNet CNN GitHub repo that does NOT match nanogpt_shakespeare or tiny_vit_cifar
    monkeypatch.setattr(
        lab_backlog.tools, "github_code_search",
        lambda q, repo="", max_results=6: {
            "status": "ok",
            "files": [{"repo": repo, "path": "resnet.py", "url": f"https://github.com/{repo}/blob/main/resnet.py"}],
        },
    )
    monkeypatch.setattr(
        lab_backlog.tools, "github_list_files", lambda repo, p="": {"status": "ok", "files": [], "dirs": []}
    )
    monkeypatch.setattr(
        lab_backlog.tools, "github_read_file",
        lambda repo, path="README.md": {
            "status": "ok",
            "content": "class ResNet(nn.Module): pass" if path.endswith(".py") else "# Tiny ResNet CNN",
        },
    )
    monkeypatch.setattr(
        lab_backlog.tools, "find_canonical_paper",
        lambda q, max_results=6: {
            "status": "ok",
            "papers": [{
                "arxiv_id": "1709.01507", "title": "Squeeze-and-Excitation Networks",
                "year": 2017, "citations": 25000, "abstract": "Channel attention for CNNs.",
            }],
        },
    )
    monkeypatch.setattr(
        lab_backlog.lab, "_arxiv_results_with_backoff",
        lambda search, budget=None: [SimpleNamespace(
            entry_id="http://arxiv.org/abs/1709.01507v1",
            primary_category="cs.CV", categories=["cs.CV"], summary="SE blocks for CNNs.",
        )],
    )

    class _FakeStruct:
        def __init__(self, schema):
            self.schema = schema

        def invoke(self, msgs):
            if self.schema is lab_backlog.RepoFingerprint:
                return lab_backlog.RepoFingerprint(
                    matched_target_id="",
                    match_reason="ResNet CNN does not match nanoGPT or Tiny ViT.",
                    model_family="ResNet CNN",
                    task_family="image_classification",
                    suggested_target_id="tiny_resnet_cifar",
                    suggested_target_name="Tiny ResNet CIFAR-10 (~150k)",
                    existing_components=["BatchNorm", "Conv2d", "ResidualSkip"],
                    scout_categories=["cs.CV", "cs.LG"],
                    title_reject_terms=["llm", "language model"],
                    search_queries=["squeeze and excitation cnn"],
                )
            return lab_backlog.BacklogSuggestions(picks=[
                lab_backlog.BacklogPick(
                    arxiv_id="1709.01507", short_name="SE-Net", why_relevant="Channel recalibration for ResNet."
                )
            ])

    monkeypatch.setattr(lab_backlog, "structured", lambda llm, schema: _FakeStruct(schema))

    draft_resnet_py = '''from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class ModelConfig:
    image_size: int = 32
    num_classes: int = 10
    width: int = 64

class Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, config.width, 3, padding=1),
            nn.BatchNorm2d(config.width),
            nn.ReLU(),
            nn.Conv2d(config.width, config.width * 2, 3, stride=2, padding=1),
            nn.BatchNorm2d(config.width * 2),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(config.width * 2, config.num_classes),
        )

    def forward(self, x: torch.Tensor, targets: torch.Tensor | None = None):
        logits = self.net(x)
        loss = F.cross_entropy(logits, targets) if targets is not None else None
        return logits, loss
'''
    from langchain_core.messages import AIMessageChunk

    class _FakeCoder:
        def stream(self, msgs):
            yield AIMessageChunk(content=f"CHANGE_SUMMARY: Tiny ResNet baseline\n```python\n{draft_resnet_py}\n```")

    monkeypatch.setattr(lab_backlog.lab, "LAB_CODER_LLM", _FakeCoder())

    res = lab_backlog.analyze_repo_or_stage_target(
        conn, repo="https://github.com/example/tiny-resnet", active_target=gpt, limit=5, staged_root=staged_root
    )
    assert res["mode"] == "staged_new_target"
    assert res["staged_target_id"] == "tiny_resnet_cifar"
    assert res["ast_errors"] == []
    stage_dir = Path(res["staged_dir"])
    assert (stage_dir / "model.py").is_file() and (stage_dir / "train.py").is_file()
    assert "1709.01507" in (stage_dir / "backlog.txt").read_text(encoding="utf-8")

    # Unapproved staged target MUST NOT appear in active targets yet
    assert "tiny_resnet_cifar" not in {t.id for t in lab_targets.list_targets()}
    assert len(lab_targets.list_staged_targets(staged_root)) == 1

    # Prepare allowed data folder & custom venv under mocked DATA_DIR
    lab_data_dir = tmp_path / "lab_data"
    lab_data_dir.mkdir()
    fake_data = _sample_cifar_npz(lab_data_dir / "cifar_custom.npz")
    custom_venv = tmp_path / "lab_venv_resnet"
    (custom_venv / "bin").mkdir(parents=True)
    (custom_venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    (custom_venv / "bin" / "python").write_text("", encoding="utf-8")

    # 1. Approval refuses BEFORE a passing bwrap smoke test
    assert lab_backlog.staged_smoke_is_valid(stage_dir) is False
    with pytest.raises(ValueError, match="smoke test"):
        lab_backlog.approve_staged_target(stage_dir, data_path=str(fake_data), user_targets_root=user_root)

    # 2. Smoke-test drafted target inside real bwrap sandbox (or mock when bwrap unavailable)
    if lab_sandbox.sandbox_ready()[0]:
        sm = lab_backlog.smoke_test_staged_target(stage_dir)
        assert sm.ok, f"Staged ResNet smoke failed: {sm}"
        assert sm.metrics["n_params"] > 50_000 and sm.metrics["grads_checked"] > 0
    else:
        monkeypatch.setattr(
            lab_sandbox, "run_in_sandbox",
            lambda *a, **kw: lab_sandbox.SandboxResult(
                ok=True, metrics={"ok": True, "n_params": 150_000, "grads_checked": 12},
                stdout="", stderr="", returncode=0,
            ),
        )
        sm = lab_backlog.smoke_test_staged_target(stage_dir)
        assert sm.ok
    assert lab_backlog.staged_smoke_is_valid(stage_dir) is True

    # Switch DATA_DIR to tmp_path after real bwrap smoke (which used real LAB_VENV) for path-guard checks
    monkeypatch.setattr(lab_sandbox, "DATA_DIR", tmp_path)

    # 3. Editing model.py after smoke invalidates the recorded smoke marker
    orig_model = (stage_dir / "model.py").read_text(encoding="utf-8")
    (stage_dir / "model.py").write_text(orig_model + "\n# edited post smoke\n", encoding="utf-8")
    assert lab_backlog.staged_smoke_is_valid(stage_dir) is False
    with pytest.raises(ValueError, match="smoke test"):
        lab_backlog.approve_staged_target(stage_dir, data_path=str(fake_data), user_targets_root=user_root)
    (stage_dir / "model.py").write_text(orig_model, encoding="utf-8")
    assert lab_backlog.staged_smoke_is_valid(stage_dir) is True

    # 4. Tampering with train.py is refused even if require_smoke=False (harness template integrity check)
    orig_harness = (stage_dir / "train.py").read_text(encoding="utf-8")
    (stage_dir / "train.py").write_text(orig_harness + "\n# tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="audited"):
        lab_backlog.approve_staged_target(
            stage_dir, data_path=str(fake_data), user_targets_root=user_root, require_smoke=False
        )
    (stage_dir / "train.py").write_text(orig_harness, encoding="utf-8")

    # 5. Unsafe dataset paths (missing, outside allowed roots, hidden file) & unsafe venvs are refused
    with pytest.raises(lab_sandbox.SandboxError, match="not found"):
        lab_backlog.approve_staged_target(stage_dir, data_path=str(lab_data_dir / "missing.npz"))
    outside_secret = tmp_path / "credentials.json"
    outside_secret.write_text('{"token": "secret"}', encoding="utf-8")
    with pytest.raises(lab_sandbox.SandboxError, match="allowed data folder"):
        lab_backlog.approve_staged_target(stage_dir, data_path=str(outside_secret))
    hidden_ds = lab_data_dir / ".env"
    hidden_ds.write_text("SECRET=1\n", encoding="utf-8")
    with pytest.raises(lab_sandbox.SandboxError, match="hidden"):
        lab_backlog.approve_staged_target(stage_dir, data_path=str(hidden_ds))
    with pytest.raises(lab_sandbox.SandboxError):
        lab_backlog.approve_staged_target(stage_dir, data_path=str(fake_data), venv="/")
    with pytest.raises(lab_sandbox.SandboxError):
        lab_backlog.approve_staged_target(stage_dir, data_path=str(fake_data), venv=str(Path.home()))

    # 6. Approval with valid local dataset + valid custom venv pins real SHA-256, clears data_env, and activates target
    approved = lab_backlog.approve_staged_target(
        stage_dir, data_path=str(fake_data), venv=str(custom_venv), user_targets_root=user_root
    )
    assert approved.id == "tiny_resnet_cifar"
    assert approved.data_env == ""
    assert approved.data_sha256 == lab_sandbox.sha256_file(fake_data)
    # Even when LAB_VIT_DATA_PATH is set to a different file, custom approved target resolves its own pinned dataset!
    other_cifar = _sample_cifar_npz(tmp_path / "other_cifar.npz", n_train=16, n_val=8)
    monkeypatch.setenv("LAB_VIT_DATA_PATH", str(other_cifar))
    assert approved.resolve_data_path() == fake_data.resolve()
    monkeypatch.delenv("LAB_VIT_DATA_PATH", raising=False)
    assert approved.venv == str(custom_venv.resolve())
    assert "tiny_resnet_cifar" in {t.id for t in lab_targets.list_targets()}
    assert lab_targets.load_target("tiny_resnet_cifar").id == "tiny_resnet_cifar"
    assert lab_targets.list_staged_targets(staged_root) == []

    # 7. Overwriting an existing custom target is refused unless allow_overwrite=True;
    #    on overwrite, cached baselines/seen papers & stale baseline repo are reset AND filenames with spaces work
    conn.execute(
        "INSERT INTO lab_baselines (fingerprint, target_id, metrics_json, created_at) VALUES (?, ?, ?, ?)",
        ("fp_old_resnet", "tiny_resnet_cifar", '{"final_val_acc": 42.0}', 1.0),
    )
    lab.mark_paper_seen(conn, "1709.01507", "SE-Net", "tested", target_id="tiny_resnet_cifar")
    conn.commit()
    stale_repo = lab.ensure_lab_repo(tmp_path / "resnet_repo", data_source=fake_data, target=approved)
    assert (stale_repo / "model.py").is_file()

    spaced_data = _sample_cifar_npz(lab_data_dir / "my data (v2).npz")
    re_staged = lab_backlog.analyze_repo_or_stage_target(
        conn, repo="https://github.com/example/tiny-resnet", active_target=gpt, limit=5, staged_root=staged_root
    )
    stage_dir2 = Path(re_staged["staged_dir"])
    with pytest.raises(FileExistsError, match="already exists"):
        lab_backlog.approve_staged_target(
            stage_dir2, data_path=str(spaced_data), user_targets_root=user_root, require_smoke=False
        )
    approved2 = lab_backlog.approve_staged_target(
        stage_dir2,
        data_path=str(spaced_data),
        user_targets_root=user_root,
        require_smoke=False,
        allow_overwrite=True,
        conn=conn,
        repo_dir=stale_repo,
    )
    assert approved2.id == "tiny_resnet_cifar"
    assert approved2.data_mount_name == "my_data_v2.npz"
    assert lab.latest_baseline(conn, target_id="tiny_resnet_cifar") is None
    assert lab.seen_arxiv_ids(conn, target_id="tiny_resnet_cifar") == set()
    assert not stale_repo.exists()

    # 8. ensure_lab_repo re-syncs model.py & dataset onto main when target files change in place
    synced_repo = lab.ensure_lab_repo(tmp_path / "resnet_repo_sync", data_source=spaced_data, target=approved2)
    assert "# v2 baseline marker" not in (synced_repo / "model.py").read_text(encoding="utf-8")
    (approved2.model_path).write_text(
        approved2.model_path.read_text(encoding="utf-8") + "\n# v2 baseline marker\n", encoding="utf-8"
    )
    lab.ensure_lab_repo(synced_repo, data_source=spaced_data, target=approved2)
    assert "# v2 baseline marker" in (synced_repo / "model.py").read_text(encoding="utf-8")

    # 9. Curation failure during staging still produces a complete, approvable draft (with draft_meta.json)
    monkeypatch.setattr(
        lab_backlog, "_curate_papers_for_spec",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("S2 429 rate limit")),
    )
    res_curate_err = lab_backlog.analyze_repo_or_stage_target(
        conn, repo="https://github.com/example/tiny-resnet", active_target=gpt, limit=5, staged_root=staged_root
    )
    stage_dir3 = Path(res_curate_err["staged_dir"])
    assert (stage_dir3 / "draft_meta.json").is_file()
    meta3 = json.loads((stage_dir3 / "draft_meta.json").read_text(encoding="utf-8"))
    assert meta3["task_family"] == "image_classification" and "429" in meta3.get("curation_warning", "")

    # 10. Failed manifest validation during approval never corrupts stage_dir/lab_target.toml
    orig_toml = (stage_dir3 / "lab_target.toml").read_text(encoding="utf-8")
    monkeypatch.setattr(lab_backlog, "_safe_mount_name", lambda name: "bad name with spaces!!")
    with pytest.raises(lab_targets.TargetManifestError, match="data_mount_name"):
        lab_backlog.approve_staged_target(
            stage_dir3, data_path=str(spaced_data), user_targets_root=user_root,
            require_smoke=False, allow_overwrite=True,
        )
    assert (stage_dir3 / "lab_target.toml").read_text(encoding="utf-8") == orig_toml

    # 11. Staging another repo with the SAME suggested ID while stage_dir3 is still pending assigns `_2`
    #     instead of deleting stage_dir3, AND malformed LLM scout_categories fall back to valid arXiv categories!
    (stage_dir3 / "model.py").write_text(
        (stage_dir3 / "model.py").read_text(encoding="utf-8") + "\n# keep draft 1 intact\n", encoding="utf-8"
    )

    class _BadCatStruct:
        def __init__(self, schema):
            self.schema = schema

        def invoke(self, msgs):
            return lab_backlog.RepoFingerprint(
                matched_target_id="",
                match_reason="Second ResNet repo.",
                model_family="ResNet CNN",
                task_family="image_classification",
                suggested_target_id="tiny_resnet_cifar",
                suggested_target_name="Second Tiny ResNet",
                existing_components=[],
                scout_categories=["cs.CV (Computer Vision)", "Machine Learning", "vision"],
                title_reject_terms=[],
                search_queries=["resnet block"],
            )

    monkeypatch.setattr(lab_backlog, "structured", lambda llm, schema: _BadCatStruct(schema))
    res_dup = lab_backlog.analyze_repo_or_stage_target(
        conn, repo="https://github.com/example/other-resnet", active_target=gpt, limit=5, staged_root=staged_root
    )
    assert res_dup["staged_target_id"] == "tiny_resnet_cifar_2"
    assert "# keep draft 1 intact" in (stage_dir3 / "model.py").read_text(encoding="utf-8")
    dup_tgt = lab_targets.load_target_from_dir(Path(res_dup["staged_dir"]))
    assert dup_tgt.scout_categories == ("cs.CV", "cs.LG")
    assert lab_backlog._sanitize_scout_categories(["cs.NE", "Machine Learning"], ["cs.CV"]) == ["cs.NE"]


# ------------------------------------------------------------------ Streamlit page smoke test

def test_lab_streamlit_page_renders_with_target_picker(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    conn = lab.connect(tmp_path / "lab.sqlite")
    run = lab.create_run(conn, {"max_papers": 1, "steps": 50}, target_id="nanogpt_shakespeare")
    conn.execute(
        "UPDATE lab_runs SET status='completed', papers_tested=1, wins=1, "
        "report_md='## Executive summary\nQK-Norm won.', thread_id='lab-20261217-test01' WHERE id=?",
        (run["id"],),
    )
    conn.commit()
    lab._save_experiment(conn, {
        "id": "exp1", "run_id": run["id"], "target_id": "nanogpt_shakespeare",
        "arxiv_id": "2010.04245", "title": "Query-Key Normalization for Transformers",
        "url": "https://arxiv.org/abs/2010.04245", "slug": "qk-norm",
        "branch": "exp/qk-norm", "status": "completed", "verdict": "WIN",
        "change_summary": "Add QK-Norm", "metric_name": "val_loss", "metric_direction": "lower",
        "baseline_metric": 1.88, "variant_metric": 1.84, "delta_metric": -0.04,
        "baseline_val_loss": 1.88, "variant_val_loss": 1.84, "delta_val_loss": -0.04,
        "baseline_params": 1784064, "variant_params": 1784068, "variant_tok_s": 4500.0,
        "seeds_used": 1, "diff_text": "--- a/model.py\n+++ b/model.py\n",
        "metrics": {"baseline": {"curve": [{"step": 0, "val_loss": 4.2}]},
                    "variant": {"curve": [{"step": 0, "val_loss": 4.1}]}},
        "created_at": time.time(),
    })

    lab._save_experiment(conn, {
        "id": "exp2", "run_id": run["id"], "target_id": "nanogpt_shakespeare",
        "arxiv_id": "2305.13245", "title": "GQA: Grouped-Query Attention",
        "url": "https://arxiv.org/abs/2305.13245", "slug": "gqa",
        "branch": "exp/gqa", "status": "completed", "verdict": "LOSS",
        "change_summary": "Use GQA", "metric_name": "val_loss", "metric_direction": "lower",
        "baseline_metric": 1.88, "variant_metric": 1.90, "delta_metric": 0.02,
        "baseline_val_loss": 1.88, "variant_val_loss": 1.90, "delta_val_loss": 0.02,
        "baseline_params": 1784064, "variant_params": 1636608, "variant_tok_s": 5000.0,
        "seeds_used": 1, "diff_text": "", "metrics": {}, "created_at": time.time() + 1.0,
    })

    monkeypatch.setattr(lab, "_conn", conn)
    monkeypatch.setattr(lab, "LAB_REPO_DIR", tmp_path / "lab_repo")
    monkeypatch.setattr(lab, "LAB_REPORTS_DIR", tmp_path / "lab_reports")
    monkeypatch.setattr(lab_sandbox, "sandbox_ready", lambda t=None: (True, "bwrap=/usr/bin/bwrap, venv=test"))

    lab_page = Path(__file__).resolve().parent.parent / "app_pages" / "lab.py"
    at = AppTest.from_file(str(lab_page), default_timeout=60)
    at.run()
    assert not at.exception
    assert any("Nightly Architecture Lab" in s.value for s in at.subheader)
    assert any("nanogpt_shakespeare" in str(sb.options) and "tiny_vit_cifar" in str(sb.options) for sb in at.selectbox)
    assert any("QK-Norm won." in m.value for m in at.markdown)

    # Selecting exp1 by ID in the Selected Paper selectbox persists even after a newer experiment is inserted
    pick_sb = next(sb for sb in at.selectbox if sb.key == "lab_inspect_exp_nanogpt_shakespeare")
    pick_sb.select("exp1").run()
    assert at.session_state["lab_inspect_exp_nanogpt_shakespeare"] == "exp1"
    lab._save_experiment(conn, {
        "id": "exp3", "run_id": run["id"], "target_id": "nanogpt_shakespeare",
        "arxiv_id": "2503.10622", "title": "Transformers without Normalization",
        "url": "https://arxiv.org/abs/2503.10622", "slug": "dyt",
        "branch": "exp/dyt", "status": "completed", "verdict": "TIE",
        "change_summary": "DyT", "metric_name": "val_loss", "metric_direction": "lower",
        "baseline_metric": 1.88, "variant_metric": 1.88, "delta_metric": 0.0,
        "baseline_val_loss": 1.88, "variant_val_loss": 1.88, "delta_val_loss": 0.0,
        "baseline_params": 1784064, "variant_params": 1784064, "variant_tok_s": 4600.0,
        "seeds_used": 1, "diff_text": "", "metrics": {}, "created_at": time.time() + 2.0,
    })
    at.run()
    assert not at.exception
    assert at.session_state["lab_inspect_exp_nanogpt_shakespeare"] == "exp1"

    # Thread-map helper holds _lock and maps run_id -> thread_id; app_pages/lab.py has no raw lab_conn.execute
    assert lab.run_thread_map(conn, {run["id"]}) == {run["id"]: "lab-20261217-test01"}
    assert lab.run_thread_map(conn, set()) == {}
    assert "lab_conn.execute(" not in lab_page.read_text(encoding="utf-8")

    # Table row-click mapper uses previously rendered IDs so an inserted top row never shifts clicks onto wrong paper
    new_rows, clicked_id = lab.resolve_table_click_exp_id(
        sel_rows=(1,),
        last_sel_rows=(),
        prev_rendered_ids=["exp2", "exp1"],
        current_ids=["exp3", "exp2", "exp1"],
    )
    assert new_rows == (1,) and clicked_id == "exp1"
    # Unchanged sel_rows on subsequent 5s refresh returns None so user's selectbox choice isn't overwritten
    assert lab.resolve_table_click_exp_id((1,), (1,), ["exp3", "exp2", "exp1"], ["exp3", "exp2", "exp1"]) == (
        (1,),
        None,
    )


# ------------------------------------------------------------------ Lab refusals (grey 'refused' status)

def test_refusal_sites_raise_lab_refused(tmp_path, monkeypatch):
    conn = lab.connect(tmp_path / "lab.sqlite")
    run = lab.create_run(conn, {"max_papers": 1, "steps": 20}, target_id="nanogpt_shakespeare")
    budget = lab.LabBudget(conn, run["id"])
    gpt = lab_targets.load_target("nanogpt_shakespeare")

    # Site 1: pre_filter_candidate rejects a vision paper for nanoGPT
    monkeypatch.setattr(
        lab,
        "_fetch_arxiv_paper",
        lambda aid, budget=None: {
            "arxiv_id": aid,
            "title": "Vision Transformer Diffusion for Images",
            "url": f"https://arxiv.org/abs/{aid}",
            "year": 2025,
            "primary_category": "cs.CV",
            "categories": ["cs.CV"],
            "abstract": "Vision diffusion model.",
        },
    )
    with pytest.raises(lab.LabRefused) as exc_pre:
        lab.scout_architecture_papers(conn, budget, explicit_arxiv_id="2501.00001", target=gpt, force=False)
    assert isinstance(exc_pre.value, ValueError)
    assert "Refused arXiv:2501.00001" in str(exc_pre.value)

    # Site 2: shortlist judge returns no picks for an otherwise category-matching paper
    monkeypatch.setattr(
        lab,
        "_fetch_arxiv_paper",
        lambda aid, budget=None: {
            "arxiv_id": aid,
            "title": "Dataset Scaling Laws for Pretraining",
            "url": f"https://arxiv.org/abs/{aid}",
            "year": 2025,
            "primary_category": "cs.LG",
            "categories": ["cs.LG"],
            "abstract": "Data curation study, no model.py change.",
        },
    )
    monkeypatch.setattr(
        lab, "_shortlist_candidates", lambda cands, tgt, budget, cap=1: ([], "no model.py architecture change")
    )
    with pytest.raises(lab.LabRefused) as exc_llm:
        lab.scout_architecture_papers(conn, budget, explicit_arxiv_id="2501.00002", target=gpt, force=False)
    assert isinstance(exc_llm.value, ValueError)
    assert "no model.py architecture change" in str(exc_llm.value)


def test_execute_run_stores_refused_status_and_reap_ignores_it(tmp_path, monkeypatch):
    conn = lab.connect(tmp_path / "lab.sqlite")
    gpt = lab_targets.load_target("nanogpt_shakespeare")
    run = lab.create_run(
        conn, {"max_papers": 1, "steps": 20, "arxiv_id": "2302.05442"}, target_id=gpt.id
    )

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "model.py").write_text("# baseline\n", encoding="utf-8")
    monkeypatch.setattr(lab_sandbox, "sandbox_ready", lambda *a, **kw: (True, "ok"))
    monkeypatch.setattr(lab, "ensure_lab_repo", lambda *a, **kw: repo_dir)
    monkeypatch.setattr(
        lab, "get_or_run_baseline", lambda *a, **kw: {"ok": True, "final_val_loss": 1.88, "seed_values": [1.88]}
    )
    monkeypatch.setattr(
        lab,
        "scout_architecture_papers",
        lambda *a, **kw: (_ for _ in ()).throw(
            lab.LabRefused(
                "Refused arXiv:2302.05442 for target 'nanogpt_shakespeare': "
                "blocked term 'vit'. Pass --force to override."
            )
        ),
    )

    out = lab.execute_run(run["id"], conn=conn, target=gpt)
    assert out["status"] == "refused"
    assert out["papers_tested"] == 0
    assert out["wins"] == 0
    assert out["error"].startswith("Refused arXiv:2302.05442")
    assert not out["error"].startswith("ValueError:")

    # reap_stale_runs must leave 'refused' rows untouched (even with a dead PID)
    conn.execute("UPDATE lab_runs SET pid = 999999 WHERE id = ?", (run["id"],))
    conn.commit()
    assert lab.reap_stale_runs(conn) == 0
    assert lab.get_run(conn, run["id"])["status"] == "refused"


def test_migrate_refused_runs_idempotent(tmp_path):
    db_path = tmp_path / "lab_mig.sqlite"
    conn = lab.connect(db_path)
    now = time.time()
    expected_ref = (
        "Refused arXiv:2101.03961 for target 'nanogpt_shakespeare': "
        "too complex. Pass --force to override."
    )
    rows = [
        ("r_old_ref", "nanogpt_shakespeare", "failed", f"ValueError: {expected_ref}"),
        ("r_real_fail", "nanogpt_shakespeare", "failed", "RuntimeError: sandbox crashed"),
        ("r_other_ve", "nanogpt_shakespeare", "failed", "ValueError: Invalid arXiv ID 'bad'"),
        ("r_done", "nanogpt_shakespeare", "completed", ""),
    ]
    for rid, tid, st, err in rows:
        conn.execute(
            "INSERT INTO lab_runs (id, target_id, status, config_json, steps_json, error, created_at, updated_at) "
            "VALUES (?, ?, ?, '{}', '[]', ?, ?, ?)",
            (rid, tid, st, err, now, now),
        )
    conn.commit()

    lab._migrate_schema(conn)
    ref_row = lab.get_run(conn, "r_old_ref")
    assert ref_row["status"] == "refused"
    assert ref_row["error"] == expected_ref
    assert lab.get_run(conn, "r_real_fail")["status"] == "failed"
    assert lab.get_run(conn, "r_other_ve")["status"] == "failed"
    assert lab.get_run(conn, "r_done")["status"] == "completed"

    # Running migration a second time changes nothing
    snap_before = conn.execute("SELECT id, status, error FROM lab_runs ORDER BY id").fetchall()
    lab._migrate_schema(conn)
    snap_after = conn.execute("SELECT id, status, error FROM lab_runs ORDER BY id").fetchall()
    assert snap_before == snap_after


def test_cli_refused_run_exits_3_no_traceback(tmp_path, monkeypatch, capsys):
    conn = lab.connect(tmp_path / "lab_cli.sqlite")
    monkeypatch.setattr(lab, "connect", lambda path=None: conn)
    monkeypatch.setattr(lab, "setup_logging", lambda **kw: None)
    monkeypatch.setattr(
        lab,
        "execute_run",
        lambda run_id, conn=None, target=None: {
            "id": run_id,
            "target_id": "nanogpt_shakespeare",
            "status": "refused",
            "papers_tested": 0,
            "wins": 0,
            "report_path": "",
            "thread_id": "",
            "error": (
                "Refused arXiv:2302.05442 for target 'nanogpt_shakespeare': "
                "blocked term 'vit'. Pass --force to override."
            ),
        },
    )
    monkeypatch.setattr("sys.argv", ["lab", "run", "--target", "nanogpt_shakespeare", "--arxiv-id", "2302.05442"])
    rc = lab.main()
    cap = capsys.readouterr()
    assert rc == 3
    assert "Traceback" not in cap.out and "Traceback" not in cap.err
    assert cap.err == ""
    lines = [ln for ln in cap.out.splitlines() if ln.strip() and not ln.startswith("batch mode:")]
    assert len(lines) == 1
    assert lines[0].startswith("Refused:")
    assert "Use --force to override." in lines[0]

    # Non-refused failure keeps exit code 1
    monkeypatch.setattr(
        lab,
        "execute_run",
        lambda run_id, conn=None, target=None: {
            "id": run_id,
            "target_id": "nanogpt_shakespeare",
            "status": "failed",
            "papers_tested": 0,
            "wins": 0,
            "report_path": "",
            "thread_id": "",
            "error": "RuntimeError: boom",
        },
    )
    assert lab.main() == 1


def test_lab_page_renders_refused_run_grey_no_error(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    conn = lab.connect(tmp_path / "lab_ui_ref.sqlite")
    run = lab.create_run(
        conn, {"max_papers": 1, "steps": 50, "arxiv_id": "2302.05442"}, target_id="nanogpt_shakespeare"
    )
    ref_err = (
        "Refused arXiv:2302.05442 for target 'nanogpt_shakespeare': "
        "blocked term 'vit'. Pass --force to override."
    )
    conn.execute("UPDATE lab_runs SET status='refused', error=? WHERE id=?", (ref_err, run["id"]))
    conn.commit()

    monkeypatch.setattr(lab, "_conn", conn)
    monkeypatch.setattr(lab, "LAB_REPO_DIR", tmp_path / "lab_repo")
    monkeypatch.setattr(lab, "LAB_REPORTS_DIR", tmp_path / "lab_reports")
    monkeypatch.setattr(lab_sandbox, "sandbox_ready", lambda t=None: (True, "bwrap=/usr/bin/bwrap, venv=test"))

    lab_page = Path(__file__).resolve().parent.parent / "app_pages" / "lab.py"
    at = AppTest.from_file(str(lab_page), default_timeout=60).run()
    assert not at.exception
    assert len(at.error) == 0, f"Refused run must not render st.error, got: {[e.value for e in at.error]}"
    caps = [c.value for c in at.caption]
    assert any("⛔ Refused: not applicable" in c for c in caps)
    override_cmd = "python -m ml_researcher.lab run --target nanogpt_shakespeare --arxiv-id 2302.05442 --force"
    assert any(override_cmd in c for c in caps)


# ------------------------------------------------------------------ Lab transient network retries

def test_network_retry_recovers_after_transport_error(tmp_path, monkeypatch, caplog):
    import google.auth.exceptions as google_auth_exc

    conn = lab.connect(tmp_path / "lab_retry1.sqlite")
    run = lab.create_run(conn, {"max_papers": 1, "steps": 20}, target_id="nanogpt_shakespeare")
    budget = lab.LabBudget(conn, run["id"], max_llm_calls=5)

    sleeps: list[float] = []
    monkeypatch.setattr(lab.time, "sleep", lambda s: sleeps.append(s))

    class _FakeRunnable:
        def __init__(self):
            self.calls = 0

        def invoke(self, msgs):
            self.calls += 1
            if self.calls == 1:
                raise google_auth_exc.TransportError("Network is unreachable")
            return SimpleNamespace(content="ok-response-secret")

    fake = _FakeRunnable()
    with caplog.at_level("WARNING", logger="ml_researcher.lab"):
        res = lab._llm_invoke(budget, fake, ["secret-prompt-text"])

    assert res.content == "ok-response-secret"
    assert fake.calls == 2
    assert budget.llm_calls == 2  # 1 initial + 1 retry
    assert sum(sleeps) == pytest.approx(30.0)
    assert all(s <= 2.0 for s in sleeps)
    steps = lab.get_run(conn, run["id"])["steps"]
    assert len(steps) == 1
    assert "retrying in 30s" in steps[0]["step"]
    assert "TransportError" in steps[0]["step"]
    assert steps[0]["status"] == "error"
    # Warning log must never include prompt or response text
    joined_logs = "\n".join(r.getMessage() for r in caplog.records)
    assert "TransportError" in joined_logs
    assert "secret-prompt-text" not in joined_logs
    assert "ok-response-secret" not in joined_logs


def test_network_retry_gives_up_after_two_retries(tmp_path, monkeypatch):
    import httpx

    conn = lab.connect(tmp_path / "lab_retry2.sqlite")
    run = lab.create_run(conn, {"max_papers": 1, "steps": 20}, target_id="nanogpt_shakespeare")
    budget = lab.LabBudget(conn, run["id"], max_llm_calls=10)

    sleeps: list[float] = []
    monkeypatch.setattr(lab.time, "sleep", lambda s: sleeps.append(s))

    class _AlwaysTimeout:
        def __init__(self):
            self.calls = 0

        def invoke(self, msgs):
            self.calls += 1
            raise httpx.ReadTimeout("timed out")

    fake = _AlwaysTimeout()
    with pytest.raises(httpx.ReadTimeout):
        lab._llm_invoke(budget, fake, ["hi"])

    assert fake.calls == 3  # 1 initial + 2 retries
    assert budget.llm_calls == 3
    assert sum(sleeps) == pytest.approx(120.0)  # 30s + 90s
    steps = lab.get_run(conn, run["id"])["steps"]
    assert len(steps) == 2
    assert "30s" in steps[0]["step"] and "90s" in steps[1]["step"]


def test_network_retry_does_not_retry_non_transient(tmp_path, monkeypatch):
    import google.auth.exceptions as google_auth_exc
    import httpx

    conn = lab.connect(tmp_path / "lab_retry3.sqlite")
    run = lab.create_run(conn, {"max_papers": 1, "steps": 20}, target_id="nanogpt_shakespeare")
    monkeypatch.setattr(lab.time, "sleep", lambda s: (_ for _ in ()).throw(AssertionError("should not sleep")))

    req = httpx.Request("POST", "https://example.invalid/v1")
    resp_400 = httpx.Response(400, request=req)
    non_transient = [
        google_auth_exc.RefreshError("token expired"),
        httpx.HTTPStatusError("bad request", request=req, response=resp_400),
        ValueError("bad schema"),
    ]
    for err in non_transient:
        budget = lab.LabBudget(conn, run["id"], max_llm_calls=5)
        calls = 0

        def _fail(e=err):
            nonlocal calls
            calls += 1
            raise e

        with pytest.raises(type(err)):
            lab._network_retry(budget, "invoke", _fail)
        assert calls == 1


def test_network_retry_stops_on_cancel_during_wait(tmp_path, monkeypatch):
    import google.auth.exceptions as google_auth_exc

    conn = lab.connect(tmp_path / "lab_retry_cancel.sqlite")
    run = lab.create_run(conn, {"max_papers": 1, "steps": 20}, target_id="nanogpt_shakespeare")
    conn.execute("UPDATE lab_runs SET status='running' WHERE id=?", (run["id"],))
    conn.commit()
    budget = lab.LabBudget(conn, run["id"], max_llm_calls=5)

    sleep_ticks = 0

    def _sleep_and_cancel(s):
        nonlocal sleep_ticks
        sleep_ticks += 1
        if sleep_ticks == 2:
            lab.request_cancel(conn, run["id"])

    monkeypatch.setattr(lab.time, "sleep", _sleep_and_cancel)
    calls = 0

    def _fail():
        nonlocal calls
        calls += 1
        raise google_auth_exc.TransportError("Network is unreachable")

    with pytest.raises(lab.LabCancelled):
        lab._network_retry(budget, "invoke", _fail)
    assert calls == 1
    assert sleep_ticks == 2


def test_network_retry_stream_discards_partial_chunks(tmp_path, monkeypatch):
    import httpx

    conn = lab.connect(tmp_path / "lab_retry_stream.sqlite")
    run = lab.create_run(conn, {"max_papers": 1, "steps": 20}, target_id="nanogpt_shakespeare")
    budget = lab.LabBudget(conn, run["id"], max_llm_calls=5)
    monkeypatch.setattr(lab.time, "sleep", lambda s: None)

    class _FlakyStream:
        def __init__(self):
            self.calls = 0

        def stream(self, msgs):
            self.calls += 1
            if self.calls == 1:
                yield SimpleNamespace(content="PARTIAL_GARBAGE_")
                raise httpx.ConnectError("connection dropped")
            yield SimpleNamespace(content="clean ")
            yield SimpleNamespace(content="model.py")

    fake = _FlakyStream()
    text = lab._llm_stream_text(budget, fake, ["write model"])
    assert text == "clean model.py"
    assert "PARTIAL_GARBAGE" not in text
    assert fake.calls == 2
    assert budget.llm_calls == 2


def test_network_retry_detects_wrapped_cause_and_oserror(tmp_path, monkeypatch):
    import errno as _errno

    import google.auth.exceptions as google_auth_exc

    conn = lab.connect(tmp_path / "lab_retry_wrap.sqlite")
    run = lab.create_run(conn, {"max_papers": 1, "steps": 20}, target_id="nanogpt_shakespeare")
    monkeypatch.setattr(lab.time, "sleep", lambda s: None)

    # Wrapped TransportError via __cause__ is retried
    budget = lab.LabBudget(conn, run["id"], max_llm_calls=5)
    attempts = 0

    def _wrapped_transport():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            try:
                raise google_auth_exc.TransportError("Network is unreachable")
            except Exception as inner:
                raise RuntimeError("SDK wrapper") from inner
        return "recovered"

    assert lab._network_retry(budget, "invoke", _wrapped_transport) == "recovered"
    assert attempts == 2

    # OSError with ENETUNREACH is retried
    attempts2 = 0

    def _os_net_err():
        nonlocal attempts2
        attempts2 += 1
        if attempts2 == 1:
            raise OSError(_errno.ENETUNREACH, "Network is unreachable")
        return "ok-os"

    assert lab._network_retry(budget, "invoke", _os_net_err) == "ok-os"
    assert attempts2 == 2

    # Wrapped RefreshError via __cause__ is NOT retried
    attempts3 = 0

    def _wrapped_refresh():
        nonlocal attempts3
        attempts3 += 1
        try:
            raise google_auth_exc.RefreshError("expired")
        except Exception as inner:
            raise RuntimeError("SDK wrapper") from inner

    with pytest.raises(RuntimeError):
        lab._network_retry(budget, "invoke", _wrapped_refresh)
    assert attempts3 == 1
