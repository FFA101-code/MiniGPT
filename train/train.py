"""Train the GPT on CPU. Logs to CSV, checkpoints the best validation loss.

Usage (defaults are tuned for a 2-core laptop without a GPU, ~45 min):
  python train/train.py
  python train/train.py --max_steps 300 --n_layer 2 --n_embd 64   # quick smoke test
"""
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch

from model import GPT, GPTConfig

ROOT = Path(__file__).resolve().parents[1]


def get_batch(data: np.ndarray, block_size: int, batch_size: int):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    return x, y


@torch.no_grad()
def estimate_loss(model, data, block_size, batch_size, iters):
    model.eval()
    losses = torch.zeros(iters)
    for k in range(iters):
        x, y = get_batch(data, block_size, batch_size)
        _, loss = model(x, y)
        losses[k] = loss.item()
    model.train()
    return losses.mean().item()


def lr_at(step, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, args.max_steps - args.warmup)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "checkpoints"))
    ap.add_argument("--block_size", type=int, default=128)
    ap.add_argument("--n_layer", type=int, default=4)
    ap.add_argument("--n_head", type=int, default=6)
    ap.add_argument("--n_embd", type=int, default=192)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_steps", type=int, default=1500)
    ap.add_argument("--max_minutes", type=float, default=0, help="stop early after this many minutes (0 = off)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min_lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--eval_iters", type=int, default=20)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)

    data_dir = Path(args.data)
    train_data = np.fromfile(data_dir / "train.bin", dtype=np.uint16)
    val_data = np.fromfile(data_dir / "val.bin", dtype=np.uint16)
    vocab_size = int(max(train_data.max(), val_data.max())) + 1

    cfg = GPTConfig(vocab_size=vocab_size, block_size=args.block_size, n_layer=args.n_layer,
                    n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout)
    model = GPT(cfg)
    print(f"model params: {model.num_params() / 1e6:.2f}M  | threads: {torch.get_num_threads()}")

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train_log.csv"
    log_f = open(log_path, "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["step", "train_loss", "val_loss", "lr", "elapsed_s"])

    best_val = float("inf")
    t0 = time.time()
    model.train()
    for step in range(args.max_steps + 1):
        lr = lr_at(step, args)
        for g in opt.param_groups:
            g["lr"] = lr

        if step % args.eval_every == 0 or step == args.max_steps:
            tr = estimate_loss(model, train_data, cfg.block_size, args.batch_size, args.eval_iters)
            va = estimate_loss(model, val_data, cfg.block_size, args.batch_size, args.eval_iters)
            elapsed = time.time() - t0
            print(f"step {step:5d} | train {tr:.4f} | val {va:.4f} | lr {lr:.2e} | {elapsed / 60:.1f} min", flush=True)
            log.writerow([step, f"{tr:.4f}", f"{va:.4f}", f"{lr:.2e}", f"{elapsed:.0f}"])
            log_f.flush()
            if va < best_val:
                best_val = va
                torch.save({"config": cfg.__dict__, "model": model.state_dict(),
                            "step": step, "val_loss": va}, out / "ckpt.pt")

        if step == args.max_steps:
            break
        if args.max_minutes and (time.time() - t0) / 60 > args.max_minutes:
            print("time limit reached")
            break

        x, y = get_batch(train_data, cfg.block_size, args.batch_size)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    log_f.close()
    print(f"best val loss {best_val:.4f} | checkpoint: {out / 'ckpt.pt'} | log: {log_path}")


if __name__ == "__main__":
    main()
