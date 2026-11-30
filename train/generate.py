"""Sample text from a trained checkpoint (pure PyTorch, for comparison with the C# server)."""
import argparse
import json
from pathlib import Path

import torch

from model import GPT, GPTConfig

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "ckpt.pt"))
    ap.add_argument("--vocab", default=str(ROOT / "data" / "vocab.json"))
    ap.add_argument("--prompt", default="ROMEO:")
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.seed:
        torch.manual_seed(args.seed)
    itos = json.loads(Path(args.vocab).read_text(encoding="utf-8"))["itos"]
    stoi = {c: i for i, c in enumerate(itos)}

    ck = torch.load(args.ckpt, map_location="cpu")
    model = GPT(GPTConfig(**ck["config"]))
    model.load_state_dict(ck["model"])
    model.eval()

    idx = torch.tensor([[stoi[c] for c in args.prompt if c in stoi]], dtype=torch.long)
    out = model.generate(idx, args.tokens, temperature=args.temperature, top_k=args.top_k)
    print("".join(itos[i] for i in out[0].tolist()))


if __name__ == "__main__":
    main()
