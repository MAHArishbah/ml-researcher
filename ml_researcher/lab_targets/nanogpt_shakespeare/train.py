"""Immutable Shakespeare CPU training & smoke-test harness for Nightly Lab A/B runs.

Executed inside a Bubblewrap (bwrap) kernel sandbox with no network and read-only /work.
Writes only /out/smoke.json or /out/metrics.json. Never edited by the LLM.
"""
from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as _F

_CROSS_ENTROPY = _F.cross_entropy
MAX_FSIZE_BYTES = 64 * 1024 * 1024   # 64 MiB cap on any file written inside the sandbox


def _apply_limits(max_mem_mb: int, threads: int) -> None:
    torch.set_num_threads(max(1, threads))
    limits = [
        (resource.RLIMIT_AS, int(max_mem_mb) * 1024 * 1024),
        (resource.RLIMIT_FSIZE, MAX_FSIZE_BYTES),
    ]
    if hasattr(resource, "RLIMIT_NPROC"):
        limits.append((resource.RLIMIT_NPROC, 64))
    for lim, value in limits:
        try:
            _soft, hard = resource.getrlimit(lim)
            eff = value if hard == resource.RLIM_INFINITY else min(value, hard)
            resource.setrlimit(lim, (eff, eff))
        except (OSError, ValueError):
            pass


def _load_shakespeare(data_path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    text = data_path.read_text(encoding="utf-8", errors="ignore")
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = np.fromiter((stoi[ch] for ch in text), dtype=np.int64, count=len(text))
    n_val = max(4096, int(len(data) * 0.1))
    return data[:-n_val], data[-n_val:], len(chars)


def _sample_batch(
    tokens: np.ndarray, batch_size: int, block_size: int, rng: np.random.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(tokens) - block_size - 1
    starts = rng.integers(0, max_start, size=batch_size)
    x = np.stack([tokens[s:s + block_size] for s in starts])
    y = np.stack([tokens[s + 1:s + 1 + block_size] for s in starts])
    return torch.from_numpy(x), torch.from_numpy(y)


def _param_count(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _run_smoke(args: argparse.Namespace) -> dict:
    from model import GPT, GPTConfig

    checks = {c.strip() for c in (args.smoke_checks or "").split(",") if c.strip()}
    torch.manual_seed(args.seed)
    cfg = GPTConfig(block_size=args.block_size, vocab_size=args.vocab_size)
    model = GPT(cfg)
    n_params = _param_count(model)
    if (not checks or "param_range" in checks) and (n_params < args.param_min or n_params > args.param_max):
        raise ValueError(f"parameter count {n_params:,} outside allowed [{args.param_min:,}, {args.param_max:,}] range")

    model.eval()
    seq_len = min(32, cfg.block_size)
    half = seq_len // 2
    x1 = torch.randint(0, cfg.vocab_size, (2, seq_len))
    with torch.no_grad():
        logits1, _ = model(x1)
    if (not checks or "logits_shape" in checks) and tuple(logits1.shape) != (2, seq_len, cfg.vocab_size):
        raise ValueError(f"unexpected logits shape {tuple(logits1.shape)}")
    if not torch.isfinite(logits1).all():
        raise ValueError("non-finite logits in eval forward pass")

    causality_diff = 0.0
    if not checks or "causality" in checks:
        x2 = x1.clone()
        x2[:, half] = (x2[:, half] + 1) % cfg.vocab_size
        with torch.no_grad():
            logits2, _ = model(x2)
        causality_diff = float((logits1[:, :half] - logits2[:, :half]).abs().max().item())
        if causality_diff > 1e-4:
            raise ValueError(f"causal mask leak detected: max diff {causality_diff:.2e} at positions < {half}")

    grads_ok = 0
    init_loss = 0.0
    if not checks or "grad_flows" in checks:
        model.train()
        y = torch.randint(0, cfg.vocab_size, (2, seq_len))
        _logits, loss = model(x1, y)
        if loss is None or not torch.isfinite(loss).all():
            raise ValueError(f"non-finite or None training loss: {loss}")
        init_loss = round(float(loss.item()), 5)
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                if not torch.isfinite(p.grad).all():
                    raise ValueError(f"non-finite gradient in parameter {name}")
                grads_ok += 1
        if grads_ok == 0:
            raise ValueError("no parameter received gradients after backward()")

    return {
        "ok": True,
        "n_params": n_params,
        "causality_max_diff": round(causality_diff, 8),
        "init_loss": init_loss,
        "grads_checked": grads_ok,
    }


@torch.no_grad()
def _eval_loss(
    model: torch.nn.Module, val_batches: list[tuple[torch.Tensor, torch.Tensor]]
) -> float:
    """Compute validation cross-entropy directly from `logits` (never trusting `model`'s returned loss)."""
    model.eval()
    losses = []
    for xb, yb in val_batches:
        logits, _ = model(xb, None)
        loss = _CROSS_ENTROPY(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / len(losses)


def _run_train(args: argparse.Namespace) -> dict:
    from model import GPT, GPTConfig

    train_tok, val_tok, vocab_size = _load_shakespeare(Path(args.data))
    torch.manual_seed(args.seed)
    train_rng = np.random.default_rng(args.seed)
    val_rng = np.random.default_rng(args.seed + 99991)

    cfg = GPTConfig(block_size=args.block_size, vocab_size=vocab_size)
    model = GPT(cfg)
    n_params = _param_count(model)

    # Fixed validation batches shared identically across baseline and every variant
    val_batches = [_sample_batch(val_tok, args.batch_size, args.block_size, val_rng) for _ in range(args.eval_batches)]

    decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 0.1}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95),
    )

    warmup = max(10, int(args.steps * 0.08))
    min_lr = args.lr * 0.1
    tokens_per_step = args.batch_size * args.block_size
    curve: list[dict] = []
    t0 = time.monotonic()
    diverged = False
    best_val = float("inf")
    last_train_loss = float("nan")

    val0 = _eval_loss(model, val_batches)
    curve.append({"step": 0, "train_loss": round(val0, 5), "val_loss": round(val0, 5), "elapsed_s": 0.0})

    model.train()
    for step in range(1, args.steps + 1):
        if step <= warmup:
            lr = args.lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr = min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        xb, yb = _sample_batch(train_tok, args.batch_size, args.block_size, train_rng)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(xb, yb)
        if loss is None or not torch.isfinite(loss).all():
            diverged = True
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        last_train_loss = float(loss.item())

        if step % args.eval_interval == 0 or step == args.steps:
            val_loss = _eval_loss(model, val_batches)
            if not math.isfinite(val_loss):
                diverged = True
                break
            best_val = min(best_val, val_loss)
            curve.append({
                "step": step,
                "train_loss": round(last_train_loss, 5),
                "val_loss": round(val_loss, 5),
                "elapsed_s": round(time.monotonic() - t0, 2),
            })

    wall_s = max(1e-3, time.monotonic() - t0)
    final_val = curve[-1]["val_loss"] if curve else float("inf")
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    steps_done = curve[-1]["step"] if curve else 0
    total_tokens = steps_done * tokens_per_step

    return {
        "ok": not diverged,
        "status": "diverged" if diverged else "ok",
        "n_params": n_params,
        "vocab_size": vocab_size,
        "steps": steps_done,
        "target_steps": args.steps,
        "total_tokens": total_tokens,
        "wall_s": round(wall_s, 2),
        "tokens_per_sec": round(total_tokens / wall_s, 1),
        "final_train_loss": round(last_train_loss, 5) if math.isfinite(last_train_loss) else None,
        "final_val_loss": round(final_val, 5) if math.isfinite(final_val) else None,
        "best_val_loss": round(best_val, 5) if math.isfinite(best_val) else None,
        "final_bpb": round(final_val / math.log(2), 5) if math.isfinite(final_val) else None,
        "peak_rss_mb": peak_rss_mb,
        "seed": args.seed,
        "curve": curve,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "train"), required=True)
    ap.add_argument("--data", default="data/shakespeare_input.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--eval-interval", type=int, default=50)
    ap.add_argument("--eval-batches", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--vocab-size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-mem-mb", type=int, default=3500)
    ap.add_argument("--smoke-checks", default="causality,logits_shape,grad_flows,param_range")
    ap.add_argument("--param-min", type=int, default=50_000)
    ap.add_argument("--param-max", type=int, default=25_000_000)
    args = ap.parse_args()

    _apply_limits(args.max_mem_mb, args.threads)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        res = _run_smoke(args) if args.mode == "smoke" else _run_train(args)
    except Exception as e:
        res = {"ok": False, "status": "error", "error": f"{type(e).__name__}: {e}"}
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    if not res.get("ok"):
        print(res.get("error", "failed"), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
