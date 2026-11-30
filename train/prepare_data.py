"""Build a character-level vocabulary and train/val splits from a raw text corpus.

Outputs (in data/):
  vocab.json  - {"itos": [...chars...]}  shared with the C# inference server
  train.bin   - uint16 token ids (90 %)
  val.bin     - uint16 token ids (10 %)
"""
import argparse
import json
from pathlib import Path

from urllib.request import urlretrieve

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Swap this URL for any other plain-text corpus (e.g. a German public-domain book).
CORPUS_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "data" / "input.txt"))
    ap.add_argument("--out", default=str(ROOT / "data"))
    args = ap.parse_args()

    corpus = Path(args.corpus)
    if not corpus.exists():
        print(f"downloading Tiny Shakespeare -> {corpus}")
        corpus.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(CORPUS_URL, corpus)

    text = corpus.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}

    ids = np.array([stoi[c] for c in text], dtype=np.uint16)
    n = int(len(ids) * 0.9)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids[:n].tofile(out / "train.bin")
    ids[n:].tofile(out / "val.bin")
    (out / "vocab.json").write_text(json.dumps({"itos": chars}, ensure_ascii=False), encoding="utf-8")

    print(f"corpus chars : {len(text):,}")
    print(f"vocab size   : {len(chars)}")
    print(f"train tokens : {n:,}")
    print(f"val tokens   : {len(ids) - n:,}")


if __name__ == "__main__":
    main()
