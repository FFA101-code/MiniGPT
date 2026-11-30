# How to put this project on a CV

Be precise: this is a small GPT-style language model, not a chatbot or an
"LLM" in the ChatGPT sense. Recruiters and interviewers respect exact wording
and will ask follow-up questions, so every claim below is something the code
actually does.

## Project entry (English)

**MiniGPT — transformer language model from scratch, served with ASP.NET Core**
_Personal project, 2026 · Python/PyTorch, C#/.NET 10, ONNX Runtime_

- Implemented a 1.8 M-parameter decoder-only transformer (multi-head causal
  self-attention, pre-norm blocks, weight-tied output head) from scratch in
  PyTorch, without high-level model libraries.
- Built the full training pipeline: character tokenizer, AdamW with warm-up
  and cosine decay, gradient clipping, validation-based checkpointing; trained
  on CPU in ~45 minutes.
- Exported the model to ONNX with dynamic sequence axes and served it from an
  ASP.NET Core minimal API using ONNX Runtime, with temperature/top-k sampling
  and token-by-token streaming over Server-Sent Events.
- Wrote a cross-language parity test that asserts the C# inference path
  reproduces PyTorch logits to within 1e-5.

## Projekteintrag (Deutsch)

**MiniGPT — Transformer-Sprachmodell von Grund auf, bereitgestellt mit ASP.NET Core**
_Privates Projekt, 2026 · Python/PyTorch, C#/.NET 10, ONNX Runtime_

- Decoder-only-Transformer (1,8 Mio. Parameter) mit Multi-Head-Self-Attention,
  Pre-Norm-Blöcken und Weight Tying eigenständig in PyTorch implementiert.
- Vollständige Trainingspipeline aufgebaut (Zeichen-Tokenizer, AdamW mit
  Warm-up und Cosine-Decay, Gradient Clipping, Checkpointing); Training auf CPU
  in ca. 45 Minuten.
- Modell nach ONNX exportiert und über eine ASP.NET-Core-Minimal-API mit ONNX
  Runtime bereitgestellt, inkl. Temperature/Top-k-Sampling und Token-Streaming
  per Server-Sent Events.
- Paritätstest zwischen PyTorch und C#-Inferenz (Abweichung < 1e-5).

## Skills line

`PyTorch · Transformers/Attention · ONNX · ONNX Runtime · ASP.NET Core Minimal APIs · SSE streaming`

## Interview questions you should be ready for

1. Walk me through what happens in one attention head. (see `CausalSelfAttention.forward`)
2. Why the causal mask, and why `-inf` before softmax rather than zero after?
3. What does weight tying buy you?
4. Why warm-up then cosine decay? What happens without gradient clipping?
5. Why export to ONNX instead of calling Python from C#?
6. Why is there no KV cache, and what would adding one change?
7. How did you prove the C# path is correct? (the parity test)
8. What would you change to train on German text? (corpus + vocab only)
