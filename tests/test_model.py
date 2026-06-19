from __future__ import annotations

import torch

from hrm_mt.config import ModelConfig
from hrm_mt.model import HRMTranslationModel, build_prefix_lm_mask


def tiny_model() -> HRMTranslationModel:
    cfg = ModelConfig(
        vocab_size=128,
        d_model=64,
        n_heads=4,
        n_layers_per_module=1,
        ff_multiplier=2.0,
        max_seq_len=32,
        h_cycles=2,
        l_cycles=3,
        bp_min_steps=2,
        bp_max_steps=5,
        gradient_checkpointing=False,
        tie_embeddings=True,
    )
    return HRMTranslationModel(cfg)


def make_batch():
    input_ids = torch.randint(4, 128, (2, 12))
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    attention_mask[1, 10:] = False
    input_ids[1, 10:] = 0
    prefix_lengths = torch.tensor([5, 6])
    labels = torch.randint(4, 128, (2, 12))
    labels[0, :4] = -100
    labels[1, :5] = -100
    labels[1, 10:] = -100
    return input_ids, labels, prefix_lengths, attention_mask


def test_prefix_mask():
    prefix = torch.tensor([3])
    valid = torch.tensor([[True, True, True, True, True]])
    mask = build_prefix_lm_mask(prefix, valid)[0, 0]
    expected = torch.tensor(
        [
            [1, 1, 1, 0, 0],
            [1, 1, 1, 0, 0],
            [1, 1, 1, 0, 0],
            [1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1],
        ],
        dtype=torch.bool,
    )
    assert torch.equal(mask, expected)


def test_forward_and_backward():
    for bp_steps in (2, 5):
        model = tiny_model()
        batch = make_batch()
        loss, metrics = model.compute_loss(*batch, bp_steps=bp_steps)
        assert torch.isfinite(loss)
        loss.backward()
        assert model.h_level.core.blocks[0].attn.gqkv.weight.grad is not None
        assert model.l_level.core.blocks[0].attn.gqkv.weight.grad is not None
        assert int(metrics["token_count"]) > 0


if __name__ == "__main__":
    test_prefix_mask()
    test_forward_and_backward()
    print("model tests passed")
