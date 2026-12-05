"""Unit tests for the from-scratch GPT in train/model.py (small config, CPU, a few seconds)."""
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))

from model import GPT, GPTConfig, GPTForExport  # noqa: E402

SMALL = GPTConfig(vocab_size=65, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)


def small_model() -> GPT:
    torch.manual_seed(0)
    return GPT(SMALL).eval()


def test_logits_have_one_row_per_position_and_one_column_per_token():
    idx = torch.randint(0, SMALL.vocab_size, (3, 10))
    logits, loss = small_model()(idx)
    assert logits.shape == (3, 10, SMALL.vocab_size)
    assert loss is None


def test_untrained_loss_is_close_to_uniform_guessing():
    idx = torch.randint(0, SMALL.vocab_size, (8, 16))
    _, loss = small_model()(idx, targets=idx)
    assert abs(loss.item() - math.log(SMALL.vocab_size)) < 0.5


def test_attention_is_causal():
    """Changing a later token must not change the logits of earlier positions."""
    model = small_model()
    a = torch.randint(0, SMALL.vocab_size, (1, 12))
    b = a.clone()
    b[0, 8] = (b[0, 8] + 1) % SMALL.vocab_size
    la, _ = model(a)
    lb, _ = model(b)
    assert torch.allclose(la[0, :8], lb[0, :8], atol=1e-6)
    assert not torch.allclose(la[0, 8:], lb[0, 8:], atol=1e-6)


def test_output_head_shares_weights_with_the_token_embedding():
    model = small_model()
    assert model.head.weight is model.tok_emb.weight


def test_generate_appends_the_requested_number_of_tokens_past_the_context_window():
    model = small_model()
    start = torch.zeros((1, 1), dtype=torch.long)
    out = model.generate(start, max_new_tokens=SMALL.block_size + 5, temperature=0.8, top_k=10)
    assert out.shape == (1, 1 + SMALL.block_size + 5)
    assert int(out.min()) >= 0 and int(out.max()) < SMALL.vocab_size


def test_one_optimizer_step_lowers_the_loss_on_the_same_batch():
    torch.manual_seed(0)
    model = GPT(SMALL).train()
    x = torch.randint(0, SMALL.vocab_size, (4, 16))
    y = torch.roll(x, -1, dims=1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    _, before = model(x, y)
    before.backward()
    opt.step()
    _, after = model(x, y)
    assert after.item() < before.item()


def test_export_wrapper_returns_only_logits():
    idx = torch.randint(0, SMALL.vocab_size, (1, 5))
    out = GPTForExport(small_model())(idx)
    assert isinstance(out, torch.Tensor) and out.shape == (1, 5, SMALL.vocab_size)


def test_default_config_matches_the_exported_model():
    exported = json.loads((ROOT / "serve" / "MiniGPT.Api" / "model" / "config.json").read_text())
    cfg = GPTConfig()
    assert (cfg.vocab_size, cfg.block_size, cfg.n_layer, cfg.n_head, cfg.n_embd) == (
        exported["vocab_size"], exported["block_size"], exported["n_layer"],
        exported["n_head"], exported["n_embd"])
    assert GPT(cfg).num_params() == exported["n_params"]
