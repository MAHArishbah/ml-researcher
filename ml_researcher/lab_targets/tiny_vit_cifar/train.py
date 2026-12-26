"""Immutable Tiny ViT CIFAR-10 CPU training & smoke-test harness for Nightly Lab A/B runs.

Executed inside a Bubblewrap (bwrap) kernel sandbox with no network and read-only /work.
Writes only /out/smoke.json or /out/metrics.json. Never edited by the LLM.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import resource
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as _F

_CROSS_ENTROPY = _F.cross_entropy
MAX_FSIZE_BYTES = 64 * 1024 * 1024   # 64 MiB cap on any file written inside the sandbox
CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32).reshape(1, 3, 1, 1)
CIFAR_STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32).reshape(1, 3, 1, 1)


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


def _balanced_slice(x: np.ndarray, y: np.ndarray, limit: int, num_classes: int) -> tuple[np.ndarray, np.ndarray]:
    if limit <= 0 or limit >= len(y):
        return x, y
    per_class = max(1, limit // num_classes)
    idxs = []
    for c in range(num_classes):
        cls_idx = np.flatnonzero(y == c)[:per_class]
        idxs.append(cls_idx)
    sel = np.concatenate(idxs)[:limit]
    return x[sel], y[sel]


def _load_cifar_dataset(
    data_path: Path, train_samples: int, val_samples: int, num_classes: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load CIFAR-10 from either the official SHA-256-verified `cifar-10-python.tar.gz` or a local `.npz`."""
    if data_path.suffix == ".npz":
        with np.load(data_path) as d:
            x_tr = d["x_train"].astype(np.float32)
            y_tr = d["y_train"].astype(np.int64)
            x_va = d["x_val"].astype(np.float32)
            y_va = d["y_val"].astype(np.int64)
        if x_tr.max() > 1.5:
            x_tr = x_tr / 255.0
            x_va = x_va / 255.0
    else:
        with tarfile.open(data_path, "r:gz") as tf:
            def _read_batch(member_suffix: str) -> tuple[np.ndarray, np.ndarray]:
                for m in tf.getmembers():
                    if m.name.endswith(member_suffix):
                        f = tf.extractfile(m)
                        if f is None:
                            continue
                        batch = pickle.load(f, encoding="bytes")
                        imgs = batch[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
                        labels = np.array(batch[b"labels"], dtype=np.int64)
                        return imgs, labels
                raise FileNotFoundError(f"missing {member_suffix} inside {data_path}")

            x_tr, y_tr = _read_batch("data_batch_1")
            x_va, y_va = _read_batch("test_batch")

    x_tr, y_tr = _balanced_slice(x_tr, y_tr, train_samples, num_classes)
    x_va, y_va = _balanced_slice(x_va, y_va, val_samples, num_classes)
    x_tr = (x_tr - CIFAR_MEAN) / CIFAR_STD
    x_va = (x_va - CIFAR_MEAN) / CIFAR_STD
    return x_tr, y_tr, x_va, y_va


def _augment_batch(xb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Lightweight deterministic CIFAR-10 augmentation: random horizontal flip + 2px pad/crop."""
    out = xb.copy()
    flip = rng.random(out.shape[0]) < 0.5
    out[flip] = out[flip, :, :, ::-1]
    pad = 2
    padded = np.pad(out, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="reflect")
    h, w = out.shape[2], out.shape[3]
    ys = rng.integers(0, 2 * pad + 1, size=out.shape[0])
    xs = rng.integers(0, 2 * pad + 1, size=out.shape[0])
    for i in range(out.shape[0]):
        out[i] = padded[i, :, ys[i]:ys[i] + h, xs[i]:xs[i] + w]
    return out


def _param_count(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _run_smoke(args: argparse.Namespace) -> dict:
    from model import TinyViT, ViTConfig

    checks = {c.strip() for c in (args.smoke_checks or "").split(",") if c.strip()}
    torch.manual_seed(args.seed)
    cfg = ViTConfig(image_size=args.image_size, num_classes=args.num_classes)
    model = TinyViT(cfg)
    n_params = _param_count(model)
    if (not checks or "param_range" in checks) and (n_params < args.param_min or n_params > args.param_max):
        raise ValueError(f"parameter count {n_params:,} outside allowed [{args.param_min:,}, {args.param_max:,}] range")

    model.eval()
    x = torch.randn(2, 3, args.image_size, args.image_size)
    with torch.no_grad():
        logits, _ = model(x)
    if (not checks or "output_shape" in checks) and tuple(logits.shape) != (2, args.num_classes):
        raise ValueError(f"unexpected output shape {tuple(logits.shape)}, expected (2, {args.num_classes})")
    if not torch.isfinite(logits).all():
        raise ValueError("non-finite logits in eval forward pass")

    grads_ok = 0
    init_loss = 0.0
    if not checks or "grad_flows" in checks:
        model.train()
        y = torch.randint(0, args.num_classes, (2,))
        _logits, loss = model(x, y)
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
        "init_loss": init_loss,
        "grads_checked": grads_ok,
    }


@torch.no_grad()
def _eval_metrics(
    model: torch.nn.Module, x_val: torch.Tensor, y_val: torch.Tensor, batch_size: int
) -> tuple[float, float]:
    """Compute validation accuracy (%) and cross-entropy directly from `logits`."""
    model.eval()
    correct = 0
    total_loss = 0.0
    n = len(y_val)
    for start in range(0, n, batch_size):
        xb = x_val[start:start + batch_size]
        yb = y_val[start:start + batch_size]
        logits, _ = model(xb, None)
        loss = _CROSS_ENTROPY(logits, yb, reduction="sum")
        total_loss += float(loss.item())
        correct += int((logits.argmax(dim=-1) == yb).sum().item())
    model.train()
    return (100.0 * correct / max(1, n)), (total_loss / max(1, n))


def _run_train(args: argparse.Namespace) -> dict:
    from model import TinyViT, ViTConfig

    x_tr, y_tr, x_va, y_va = _load_cifar_dataset(
        Path(args.data), args.train_samples, args.val_samples, args.num_classes
    )
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    cfg = ViTConfig(image_size=args.image_size, num_classes=args.num_classes)
    model = TinyViT(cfg)
    n_params = _param_count(model)

    x_val_t = torch.from_numpy(x_va)
    y_val_t = torch.from_numpy(y_va)

    decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 0.05}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.999),
    )

    warmup = max(10, int(args.steps * 0.1))
    min_lr = args.lr * 0.05
    curve: list[dict] = []
    t0 = time.monotonic()
    diverged = False
    best_acc = 0.0
    best_loss = float("inf")
    last_train_loss = float("nan")

    acc0, loss0 = _eval_metrics(model, x_val_t, y_val_t, batch_size=max(64, args.batch_size))
    curve.append({
        "step": 0, "train_loss": round(loss0, 5), "val_loss": round(loss0, 5),
        "val_acc": round(acc0, 3), "elapsed_s": 0.0,
    })

    model.train()
    n_train = len(y_tr)
    for step in range(1, args.steps + 1):
        if step <= warmup:
            lr = args.lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr = min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        idx = rng.integers(0, n_train, size=args.batch_size)
        xb = torch.from_numpy(_augment_batch(x_tr[idx], rng))
        yb = torch.from_numpy(y_tr[idx])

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
            val_acc, val_loss = _eval_metrics(model, x_val_t, y_val_t, batch_size=max(64, args.batch_size))
            if not math.isfinite(val_loss):
                diverged = True
                break
            best_acc = max(best_acc, val_acc)
            best_loss = min(best_loss, val_loss)
            curve.append({
                "step": step,
                "train_loss": round(last_train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_acc": round(val_acc, 3),
                "elapsed_s": round(time.monotonic() - t0, 2),
            })

    wall_s = max(1e-3, time.monotonic() - t0)
    final_acc = curve[-1]["val_acc"] if curve else 0.0
    final_loss = curve[-1]["val_loss"] if curve else float("inf")
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    steps_done = curve[-1]["step"] if curve else 0
    total_samples = steps_done * args.batch_size

    return {
        "ok": not diverged,
        "status": "diverged" if diverged else "ok",
        "n_params": n_params,
        "num_classes": args.num_classes,
        "steps": steps_done,
        "target_steps": args.steps,
        "wall_s": round(wall_s, 2),
        "samples_per_sec": round(total_samples / wall_s, 1),
        "final_train_loss": round(last_train_loss, 5) if math.isfinite(last_train_loss) else None,
        "final_val_loss": round(final_loss, 5) if math.isfinite(final_loss) else None,
        "best_val_loss": round(best_loss, 5) if math.isfinite(best_loss) else None,
        "final_val_acc": round(final_acc, 3),
        "best_val_acc": round(best_acc, 3),
        "peak_rss_mb": peak_rss_mb,
        "seed": args.seed,
        "curve": curve,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "train"), required=True)
    ap.add_argument("--data", default="data/cifar-10-python.tar.gz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--eval-interval", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--image-size", type=int, default=32)
    ap.add_argument("--num-classes", type=int, default=10)
    ap.add_argument("--train-samples", type=int, default=4000)
    ap.add_argument("--val-samples", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-mem-mb", type=int, default=3500)
    ap.add_argument("--smoke-checks", default="output_shape,grad_flows,param_range")
    ap.add_argument("--param-min", type=int, default=50_000)
    ap.add_argument("--param-max", type=int, default=15_000_000)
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
