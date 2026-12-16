"""Offline unit, security, multi-target, migration, backlog, anti-loop, git-branch, and UI tests
for Nightly Architecture Lab (zero network, zero real ~/.ml_researcher writes)."""
import json
import sqlite3
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from ml_researcher import graph, lab, lab_sandbox, lab_targets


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
    assert gpt.seeds == 1
    assert "causality" in gpt.smoke_checks
    assert len(gpt.scout_queries) == 2
    assert "cs.LG" in gpt.scout_categories and "cs.CL" in gpt.scout_categories
    assert "jepa" in gpt.title_reject_terms and "vit" in gpt.title_reject_terms

    vit = lab_targets.load_target("tiny_vit_cifar")
    assert vit.editable_files == ("model.py",)
    assert vit.metric == "val_acc" and vit.direction == "higher"
    assert vit.win_threshold == pytest.approx(0.5)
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
    fake_venv = tmp_path / "venv"
    (fake_venv / "bin").mkdir(parents=True)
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

    ok_res = lab_sandbox.run_in_sandbox(base_src, data_path, mode="smoke", timeout_s=90, target=gpt)
    assert ok_res.ok, f"Baseline smoke failed: {ok_res}"
    assert ok_res.metrics["causality_max_diff"] == 0.0
    assert 500_000 < ok_res.metrics["n_params"] < 5_000_000

    # Mutate attention to be non-causal (is_causal=False) — smoke test must catch future-token leakage!
    leaky_src = base_src.replace("is_causal=True", "is_causal=False")
    assert leaky_src != base_src
    bad_res = lab_sandbox.run_in_sandbox(leaky_src, data_path, mode="smoke", timeout_s=90, target=gpt)
    assert not bad_res.ok
    assert "causal mask leak" in (bad_res.metrics.get("error") or bad_res.stderr).lower()


@pytest.mark.skipif(not lab_sandbox.sandbox_ready()[0], reason="bwrap or lab_venv not available")
def test_real_bwrap_tiny_vit_smoke_and_mini_train(tmp_path):
    vit = lab_targets.load_target("tiny_vit_cifar")
    vit_src = vit.model_path.read_text(encoding="utf-8")

    # Smoke passes without causality check (bidirectional attention), checks shape (2, 10) & grads
    sm = lab_sandbox.run_in_sandbox(vit_src, None, mode="smoke", timeout_s=90, target=vit)
    assert sm.ok, f"Tiny ViT smoke failed: {sm}"
    assert 1_000_000 <= sm.metrics["n_params"] <= 2_200_000
    assert sm.metrics["grads_checked"] > 10
    assert "causality_max_diff" not in sm.metrics

    # Bad output shape fails smoke check
    bad_shape_src = vit_src.replace("logits = self.head(x[:, 0])", "logits = self.head(x[:, 0])[:, :5]")
    bad_sm = lab_sandbox.run_in_sandbox(bad_shape_src, None, mode="smoke", timeout_s=90, target=vit)
    assert not bad_sm.ok
    assert "unexpected output shape" in (bad_sm.metrics.get("error") or bad_sm.stderr).lower()

    # Tiny synthetic .npz train run (5 steps) verifies harness + metrics end-to-end inside bwrap
    npz_path = _sample_cifar_npz(tmp_path / "cifar_tiny.npz")
    vit_npz = lab_targets.LabTarget(**{**vit.__dict__, "data_mount_name": "cifar_tiny.npz"})
    tr = lab_sandbox.run_in_sandbox(
        vit_src, npz_path, mode="train", steps=5, eval_interval=5, batch_size=16,
        timeout_s=90, target=vit_npz, verify_data_hash=False,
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
        lambda aid: {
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
        lambda aid: {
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
    assert len(gpt_backlog) == 14
    assert gpt_backlog[0] == "2305.13245"
    assert "2410.05258" not in gpt_backlog

    # Mark first backlog paper (GQA 2305.13245) as already seen for nanoGPT
    lab.mark_paper_seen(conn, "2305.13245", "GQA", "tested", target_id=gpt.id)

    # Mock arXiv scouting returning 0 new papers
    monkeypatch.setattr(lab.tools, "_pace", lambda *a, **kw: None)
    monkeypatch.setattr(lab.arxiv.Client, "results", lambda self, search: iter([]))

    fetched_ids: list[str] = []

    def fake_fetch(aid: str):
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
        lambda aid: (fetched_ids.append(aid) or {
            "arxiv_id": aid, "title": "Going deeper with Image Transformers",
            "url": f"https://arxiv.org/abs/{aid}", "primary_category": "cs.CV", "abstract": "LayerScale for ViT.",
        }),
    )
    picked_vit = lab.scout_architecture_papers(conn, budget_v, max_papers=2, target=vit)
    assert len(picked_vit) == 1
    assert picked_vit[0]["arxiv_id"] == "2103.17239"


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
    # lower is better (val_loss)
    assert lab.classify_verdict(2.00, 1.95, True, direction="lower", threshold=0.01) == "WIN"
    assert lab.classify_verdict(2.00, 1.995, True, direction="lower", threshold=0.01) == "TIE"
    assert lab.classify_verdict(2.00, 2.05, True, direction="lower", threshold=0.01) == "LOSS"
    assert lab.classify_verdict(2.00, 1.80, False, direction="lower", threshold=0.01) == "FAILED"

    # higher is better (val_acc percentage points, threshold +0.5)
    assert lab.classify_verdict(50.0, 50.6, True, direction="higher", threshold=0.5) == "WIN"
    assert lab.classify_verdict(50.0, 50.3, True, direction="higher", threshold=0.5) == "TIE"
    assert lab.classify_verdict(50.0, 49.4, True, direction="higher", threshold=0.5) == "LOSS"
    assert lab.classify_verdict(50.0, None, True, direction="higher", threshold=0.5) == "FAILED"


def test_multiseed_vit_execute_run_uses_mean_over_three_seeds(tmp_path, monkeypatch):
    conn = lab.connect(tmp_path / "lab.sqlite")
    vit = lab_targets.load_target("tiny_vit_cifar")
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
    # Variant seeds:  50.4, 51.0, 51.0 -> mean 50.8 (delta +0.8 >= +0.5 -> WIN!)
    acc_map = {
        ("base", 1337): 50.0, ("base", 1338): 50.2, ("base", 1339): 49.8,
        ("var", 1337): 50.4, ("var", 1338): 51.0, ("var", 1339): 51.0,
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
    assert exp["seeds_used"] == 3
    assert exp["baseline_metric"] == pytest.approx(50.0)
    assert exp["variant_metric"] == pytest.approx(50.8)
    assert exp["delta_metric"] == pytest.approx(0.8)


def test_execute_run_end_to_end_caching_report_and_thread(tmp_path, monkeypatch):
    conn = lab.connect(tmp_path / "lab.sqlite")
    gpt = lab_targets.load_target("nanogpt_shakespeare")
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


# ------------------------------------------------------------------ Streamlit page smoke test

def test_lab_streamlit_page_renders_with_target_picker(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    conn = lab.connect(tmp_path / "lab.sqlite")
    monkeypatch.setattr(lab, "_conn", conn)
    monkeypatch.setattr(lab, "LAB_REPO_DIR", tmp_path / "lab_repo")
    monkeypatch.setattr(lab, "LAB_REPORTS_DIR", tmp_path / "lab_reports")
    monkeypatch.setattr(lab_sandbox, "sandbox_ready", lambda t=None: (True, "bwrap=/usr/bin/bwrap, venv=test"))

    lab_page = Path(__file__).resolve().parent.parent / "app_pages" / "lab.py"
    at = AppTest.from_file(str(lab_page), default_timeout=15)
    at.run()
    assert not at.exception
    assert any("Nightly Architecture Lab" in s.value for s in at.subheader)
    assert any("nanogpt_shakespeare" in str(sb.options) and "tiny_vit_cifar" in str(sb.options) for sb in at.selectbox)
