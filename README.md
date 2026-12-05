# MiniGPT — a GPT language model from scratch, served from ASP.NET Core

A small decoder-only transformer (the same architecture family as GPT-2) written
from scratch in PyTorch, trained on a laptop CPU, exported to ONNX, and served
by a .NET 10 minimal API with token-by-token streaming.

The point of the project is to own every layer of the stack: the attention
maths, the training loop, the model export, and the production-style inference
service in C#.

```
text corpus ──► char tokenizer ──► PyTorch GPT (train) ──► ONNX export
                                                              │
                 browser ◄── SSE stream ◄── ASP.NET Core ◄── ONNX Runtime
```

## What is inside

| Part | Tech | File(s) |
|---|---|---|
| Tokenizer + dataset | Python / NumPy | `train/prepare_data.py` |
| Model (attention, MLP, blocks, weight tying) | PyTorch, hand-written | `train/model.py` |
| Training loop (AdamW, warmup + cosine LR, grad clipping, checkpoints) | PyTorch | `train/train.py` |
| ONNX export + PyTorch/ONNX parity test | torch.onnx, onnxruntime | `train/export_onnx.py` |
| Inference server (tokenizer, sampler, decoding loop, REST + SSE) | C# 14, .NET 10, ONNX Runtime | `serve/MiniGPT.Api/` |
| Browser UI | plain HTML + EventSource | `serve/MiniGPT.Api/wwwroot/index.html` |
| Cross-language parity test (PyTorch vs C# logits) | Python | `train/parity_check.py` |

### Model

| Hyper-parameter | Value |
|---|---|
| Type | decoder-only transformer, pre-norm, causal self-attention |
| Layers / heads / embedding | 4 / 6 / 192 |
| Context length | 128 characters |
| Vocabulary | 65 characters |
| Parameters | 1.8 M |
| Training data | Tiny Shakespeare (1.1 M characters) |

The model is deliberately small so it trains in about 45 minutes on a two-core
laptop with no GPU. It learns spelling, punctuation, line structure and the
play-script format; it produces Shakespeare-flavoured text, not answers.

### Training results

Trained on a ThinkPad T470 (Intel i5-7300U, 2 cores, 8 GB RAM, no GPU).

| Metric | Value |
|---|---|
| Steps | 1 500 (batch 32 × 128 tokens) |
| Wall time | 45 min on CPU |
| Validation loss | 4.14 → **1.72** (cross-entropy, nats/char) |
| PyTorch vs ONNX Runtime | max logit diff 6.7e-6 |
| PyTorch vs C# server | max logit diff 2.9e-6 |
| C# generation speed | ~270 tokens/s (100 tokens in 0.37 s) |

![training curve](docs/loss_curve.png)

Sample from the C# server (`prompt="JULIET:"`, temperature 0.8, top-k 40):

```
JULIET:
That friend;
And their you have anged storrow not breen thee.

BENVOLIO:
So us, God heart; and you blear and what
and thou mine prosed to there in the the grieft,
I would her we being or we act in the gentless
And show'd the plains of the pourts noty him thee
```

It has learned the play-script layout, speaker names, line lengths, Early
Modern English word shapes and punctuation. Meaning is beyond a 1.8 M-parameter
character model, which is the honest limit of this size.

## Run it

The trained model is included in `serve/MiniGPT.Api/model/`, so to try it without training you only
need the [.NET 10 SDK](https://dotnet.microsoft.com/download): run step 2 and open the page.
Step 1 retrains the model from scratch (the corpus is downloaded automatically).

```powershell
# 1. Python side
pip install -r requirements.txt
python train/prepare_data.py          # builds data/vocab.json, train.bin, val.bin
python train/train.py                 # ~45 min on CPU, writes checkpoints/ckpt.pt
python train/export_onnx.py           # writes serve/MiniGPT.Api/model/{minigpt.onnx,vocab.json,config.json}

# 2. .NET side
dotnet run --project serve/MiniGPT.Api      # listens on http://localhost:5150
# open http://localhost:5150

# 3. Prove C# == PyTorch
python train/parity_check.py --url http://localhost:5150
```

### API

| Method | Route | Purpose |
|---|---|---|
| GET | `/api/info` | architecture, parameter count, training stats |
| POST | `/api/generate` | `{prompt, maxTokens, temperature, topK, seed}` → `{text}` |
| GET | `/api/generate/stream?prompt=…` | Server-Sent Events, one token per event |
| GET | `/api/debug/logits?text=…` | raw last-position logits (used by the parity test) |

## Tests

```bash
dotnet test serve/MiniGPT.Tests     # 17 xUnit tests
pip install pytest && pytest tests  # 8 pytest tests
```

- **.NET (xUnit):** tokenizer round trip and unknown characters, top-k and temperature sampling,
  seeded sampling is repeatable, and end-to-end generation against the real exported ONNX model
  (prompt longer than the context window, empty prompt, same seed gives the same text).
- **Python (pytest):** output shapes, attention is causal (changing a later token does not change
  earlier logits), weight tying, untrained loss is close to `ln(vocab)`, one optimizer step lowers
  the loss, and the default config matches the exported model's parameter count.

## Design notes

- **Attention is written by hand** (`CausalSelfAttention`): one fused QKV
  projection, head split, scaled dot-product, lower-triangular mask, softmax,
  head merge. No `nn.MultiheadAttention`, no Hugging Face.
- **Weight tying** shares the token-embedding matrix with the output head,
  which cuts parameters and is what GPT-2 does.
- **Export contract**: the ONNX graph takes `input_ids: int64[batch, seq]` and
  returns `logits: float32[batch, seq, vocab]` with dynamic axes, so the C#
  side can send any prompt length up to the context window.
- **Inference in C#** is a full recompute per generated token (no KV cache).
  At 1.8 M parameters this is fast enough and keeps the decoding loop trivial
  to read. Sampling (temperature + top-k) is done in double precision.
- **Parity test**: `parity_check.py` runs the same text through PyTorch and
  through the running C# server and asserts the logits agree to 1e-4. This
  catches tokenizer drift, tensor-type mistakes and export regressions.

## Possible next steps

- Byte-pair tokenizer instead of characters.
- KV cache in the C# decoder for longer generations.
- Train on a German corpus (the corpus is a one-line change in `prepare_data.py`).
- Blazor front end replacing the static page.
