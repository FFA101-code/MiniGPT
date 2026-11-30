"""Export the trained checkpoint to ONNX and verify ONNX Runtime matches PyTorch."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from model import GPT, GPTConfig, GPTForExport

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "ckpt.pt"))
    ap.add_argument("--out", default=str(ROOT / "serve" / "MiniGPT.Api" / "model" / "minigpt.onnx"))
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    cfg = GPTConfig(**ck["config"])
    model = GPT(cfg)
    model.load_state_dict(ck["model"])
    model.eval()
    wrapped = GPTForExport(model).eval()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randint(0, cfg.vocab_size, (1, 16), dtype=torch.long)
    torch.onnx.export(
        wrapped, (dummy,), str(out),
        input_names=["input_ids"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "logits": {0: "batch", 1: "seq"}},
        opset_version=17, dynamo=False,
    )
    print(f"exported -> {out} ({out.stat().st_size / 1e6:.2f} MB)")

    # sidecar files the C# server needs: vocabulary + model config
    shutil.copy(ROOT / "data" / "vocab.json", out.parent / "vocab.json")
    (out.parent / "config.json").write_text(json.dumps({
        **cfg.__dict__, "n_params": model.num_params(),
        "train_step": ck.get("step"), "val_loss": ck.get("val_loss"),
    }, indent=2), encoding="utf-8")
    print(f"wrote {out.parent / 'vocab.json'} and {out.parent / 'config.json'}")

    # parity check at a sequence length different from the export dummy
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    test = torch.randint(0, cfg.vocab_size, (1, 37), dtype=torch.long)
    with torch.no_grad():
        ref = wrapped(test).numpy()
    got = sess.run(["logits"], {"input_ids": test.numpy()})[0]
    diff = float(np.abs(ref - got).max())
    status = "OK" if diff < 1e-4 else "MISMATCH"
    print(f"max |torch - onnxruntime| = {diff:.2e}  ->  {status}")


if __name__ == "__main__":
    main()
