"""Render the training curve from checkpoints/train_log.csv to docs/loss_curve.png."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(ROOT / "checkpoints" / "train_log.csv")))
steps = [int(r["step"]) for r in rows]
plt.figure(figsize=(7, 4))
plt.plot(steps, [float(r["train_loss"]) for r in rows], label="train")
plt.plot(steps, [float(r["val_loss"]) for r in rows], label="val")
plt.xlabel("step")
plt.ylabel("cross-entropy loss")
plt.title("MiniGPT training curve")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
out = ROOT / "docs" / "loss_curve.png"
out.parent.mkdir(exist_ok=True)
plt.savefig(out, dpi=120)
print(f"saved {out}")
