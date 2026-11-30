"""Prove the C# server reproduces PyTorch: compare last-position logits for the same text.

Start the server first:  dotnet run --project serve/MiniGPT.Api
Then:                    python train/parity_check.py --url http://localhost:5150
"""
import argparse
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import torch

from model import GPT, GPTConfig

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:5150")
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "ckpt.pt"))
    ap.add_argument("--vocab", default=str(ROOT / "data" / "vocab.json"))
    ap.add_argument("--text", default="ROMEO:\nBut soft, what light through yonder window breaks?")
    args = ap.parse_args()

    itos = json.loads(Path(args.vocab).read_text(encoding="utf-8"))["itos"]
    stoi = {c: i for i, c in enumerate(itos)}
    ids = [stoi[c] for c in args.text if c in stoi]

    ck = torch.load(args.ckpt, map_location="cpu")
    model = GPT(GPTConfig(**ck["config"]))
    model.load_state_dict(ck["model"])
    model.eval()
    with torch.no_grad():
        ref = model(torch.tensor([ids]))[0][0, -1].numpy()

    with urlopen(f"{args.url}/api/debug/logits?{urlencode({'text': args.text})}") as r:
        got = json.load(r)
    assert got["ids"] == ids, "tokenizer mismatch between Python and C#"
    cs = np.array(got["logits"], dtype=np.float32)

    diff = float(np.abs(ref - cs).max())
    print(f"tokens compared      : {len(ids)}")
    print(f"argmax torch / C#    : {itos[int(ref.argmax())]!r} / {itos[int(cs.argmax())]!r}")
    print(f"max |torch - C#|     : {diff:.2e}  ->  {'OK' if diff < 1e-4 else 'MISMATCH'}")


if __name__ == "__main__":
    main()
