from __future__ import annotations

import math
from dataclasses import asdict
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig


def parameterless_rms_norm(x: Tensor, eps: float) -> Tensor:
    """RMSNorm without the learnable gamma parameter used by HRM-Text."""
    return F.rms_norm(x, (x.shape[-1],), weight=None, eps=eps)


def build_prefix_lm_mask(prefix_lengths: Tensor, valid_tokens: Tensor) -> Tensor:
    """Build a boolean PrefixLM attention mask.

    Args:
        prefix_lengths: [B], number of input/prefix tokens, including <sep>.
        valid_tokens: [B, S], True for non-padding input tokens.

    Returns:
        Boolean mask [B, 1, S, S]. True means the key is visible.

    Prefix queries can see every prefix key bidirectionally. Response queries can
    see the full prefix and response keys up to their own position. Padding keys
    are hidden. Padding queries are given a harmless path to key 0 to avoid rows
    with no valid key in attention kernels.
    """
    if prefix_lengths.ndim != 1 or valid_tokens.ndim != 2:
        raise ValueError("Expected prefix_lengths=[B] and valid_tokens=[B,S]")
    batch, seq_len = valid_tokens.shape
    if prefix_lengths.shape[0] != batch:
        raise ValueError("Batch dimension mismatch")

    device = valid_tokens.device
    q = torch.arange(seq_len, device=device).view(1, seq_len, 1)
    k = torch.arange(seq_len, device=device).view(1, 1, seq_len)
    p = prefix_lengths.to(device=device).view(batch, 1, 1)

    prefix_region = (q < p) & (k < p)
    response_region = (q >= p) & (k <= q)
    allowed = prefix_region | response_region
    allowed = allowed & valid_tokens[:, None, :]  # hide padding keys

    invalid_queries = ~valid_tokens[:, :, None]
    safe_key = (k == 0).expand(batch, seq_len, seq_len)
    allowed = allowed | (invalid_queries & safe_key)
    return allowed[:, None, :, :]


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, theta: float) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE head dimension must be even")
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        frequencies = torch.outer(positions, inv_freq)
        emb = torch.cat((frequencies, frequencies), dim=-1)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    def forward(self, seq_len: int, dtype: torch.dtype, device: torch.device) -> tuple[Tensor, Tensor]:
        if seq_len > self.cos.shape[0]:
            raise ValueError(f"Sequence length {seq_len} exceeds configured maximum {self.cos.shape[0]}")
        return (
            self.cos[:seq_len].to(device=device, dtype=dtype),
            self.sin[:seq_len].to(device=device, dtype=dtype),
        )


def _rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    # x: [B, H, S, D], cos/sin: [S, D]
    cos = cos.view(1, 1, cos.shape[0], cos.shape[1])
    sin = sin.view(1, 1, sin.shape[0], sin.shape[1])
    return x * cos + _rotate_half(x) * sin


class SigmoidGatedSelfAttention(nn.Module):
    """Multi-head self-attention with a per-head sigmoid output gate."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout

        # gate, query, key, value: four d_model-sized projections.
        self.gqkv = nn.Linear(cfg.d_model, 4 * cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self._reset_parameters(cfg.n_layers_per_module)

    def _reset_parameters(self, n_layers: int) -> None:
        nn.init.trunc_normal_(self.gqkv.weight, std=1.0 / math.sqrt(self.d_model))
        # Scale residual outputs for a calmer recurrent initialization.
        nn.init.trunc_normal_(
            self.out_proj.weight,
            std=1.0 / math.sqrt(self.d_model * max(1, 2 * n_layers)),
        )

    def forward(self, x: Tensor, attn_mask: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        batch, seq_len, _ = x.shape
        gate, query, key, value = self.gqkv(x).chunk(4, dim=-1)

        def split_heads(t: Tensor) -> Tensor:
            return t.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        gate = split_heads(gate)
        query = _apply_rope(split_heads(query), cos, sin)
        key = _apply_rope(split_heads(key), cos, sin)
        value = split_heads(value)

        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attended = torch.sigmoid(gate) * attended
        attended = attended.transpose(1, 2).contiguous().view(batch, seq_len, self.d_model)
        return self.out_proj(attended)


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        # Match a conventional 4x FFN parameter budget after GLU's extra branch.
        hidden = int(cfg.ff_multiplier * cfg.d_model * 2.0 / 3.0)
        hidden = max(256, ((hidden + 255) // 256) * 256)
        self.gate_up = nn.Linear(cfg.d_model, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, cfg.d_model, bias=False)
        nn.init.trunc_normal_(self.gate_up.weight, std=1.0 / math.sqrt(cfg.d_model))
        nn.init.trunc_normal_(
            self.down.weight,
            std=1.0 / math.sqrt(hidden * max(1, 2 * cfg.n_layers_per_module)),
        )

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class PreNormBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn = SigmoidGatedSelfAttention(cfg)
        self.mlp = SwiGLU(cfg)
        self.norm_eps = cfg.norm_eps

    def forward(self, x: Tensor, attn_mask: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        x = x + self.attn(parameterless_rms_norm(x, self.norm_eps), attn_mask, cos, sin)
        x = x + self.mlp(parameterless_rms_norm(x, self.norm_eps))
        return x


class MagicNormModule(nn.Module):
    """Internal PreNorm blocks capped by a final parameterless RMSNorm."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([PreNormBlock(cfg) for _ in range(cfg.n_layers_per_module)])
        self.norm_eps = cfg.norm_eps
        self.gradient_checkpointing = cfg.gradient_checkpointing

    def forward(
        self,
        x: Tensor,
        attn_mask: Tensor,
        cos: Tensor,
        sin: Tensor,
        valid_tokens: Tensor,
    ) -> Tensor:
        for block in self.blocks:
            if (
                self.gradient_checkpointing
                and self.training
                and torch.is_grad_enabled()
                and x.requires_grad
            ):
                x = checkpoint(
                    block,
                    x,
                    attn_mask,
                    cos,
                    sin,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                x = block(x, attn_mask, cos, sin)
        x = parameterless_rms_norm(x, self.norm_eps)
        return x * valid_tokens.unsqueeze(-1).to(dtype=x.dtype)


class RecurrentLevel(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.core = MagicNormModule(cfg)

    def forward(
        self,
        hidden_state: Tensor,
        input_injection: Tensor,
        attn_mask: Tensor,
        cos: Tensor,
        sin: Tensor,
        valid_tokens: Tensor,
    ) -> Tensor:
        return self.core(hidden_state + input_injection, attn_mask, cos, sin, valid_tokens)


class HRMTranslationModel(nn.Module):
    """Decoder-style PrefixLM with dual-timescale H/L recurrence.

    The default schedule is L,L,L,H repeated twice (H2L3). H and L are separate
    parameter sets. The initial H state comes from token embeddings; the initial
    L state is a fixed random buffer broadcast across tokens.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.trunc_normal_(self.token_embedding.weight, std=1.0 / math.sqrt(cfg.d_model))
        self.embedding_scale = math.sqrt(cfg.d_model)

        self.h_level = RecurrentLevel(cfg)
        self.l_level = RecurrentLevel(cfg)
        self.rotary = RotaryEmbedding(
            cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta
        )
        z_l = torch.empty(cfg.d_model, dtype=torch.float32)
        nn.init.trunc_normal_(z_l, std=1.0)
        self.register_buffer("z_l_init", z_l, persistent=True)

        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        nn.init.trunc_normal_(self.lm_head.weight, std=1.0 / math.sqrt(cfg.d_model))
        if cfg.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight

    def credit_horizon(self, step: int, total_steps: int) -> int:
        warmup_steps = max(1, int(total_steps * self.cfg.credit_warmup_ratio))
        progress = min(1.0, max(0.0, step / warmup_steps))
        delta = self.cfg.bp_max_steps - self.cfg.bp_min_steps
        return self.cfg.bp_min_steps + int(progress * delta)

    def forward(
        self,
        input_ids: Tensor,
        prefix_lengths: Tensor,
        attention_mask: Optional[Tensor] = None,
        bp_steps: Optional[int] = None,
    ) -> Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [B,S]")
        batch, seq_len = input_ids.shape
        if seq_len > self.cfg.max_seq_len:
            raise ValueError(
                f"Input length {seq_len} exceeds max_seq_len={self.cfg.max_seq_len}"
            )
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = attention_mask.to(dtype=torch.bool)

        attn_mask = build_prefix_lm_mask(prefix_lengths, attention_mask)
        x = self.token_embedding(input_ids) * self.embedding_scale
        x = x * attention_mask.unsqueeze(-1).to(dtype=x.dtype)
        cos, sin = self.rotary(seq_len, x.dtype, x.device)

        z_h = x
        z_l = self.z_l_init.to(dtype=x.dtype).view(1, 1, -1).expand(batch, seq_len, -1)
        z_l = z_l * attention_mask.unsqueeze(-1).to(dtype=x.dtype)

        if bp_steps is None:
            bp_steps = self.cfg.bp_max_steps
        if not (2 <= bp_steps <= self.cfg.h_cycles * (self.cfg.l_cycles + 1)):
            raise ValueError("Invalid bp_steps")

        # Same allocation as the official HRM-Text implementation: prioritize H
        # steps, with at least one L step in the truncated gradient horizon.
        h_bp_steps = min(self.cfg.h_cycles, bp_steps - 1)
        l_bp_steps = bp_steps - h_bp_steps
        total_l_steps = self.cfg.h_cycles * self.cfg.l_cycles

        l_index = 0
        outer_grad_enabled = torch.is_grad_enabled()
        for h_index in range(self.cfg.h_cycles):
            for _ in range(self.cfg.l_cycles):
                track_l = outer_grad_enabled and l_index >= total_l_steps - l_bp_steps
                with torch.set_grad_enabled(track_l):
                    z_l = self.l_level(
                        z_l, z_h, attn_mask, cos, sin, attention_mask
                    )
                if not track_l:
                    z_l = z_l.detach()
                l_index += 1

            track_h = outer_grad_enabled and h_index >= self.cfg.h_cycles - h_bp_steps
            with torch.set_grad_enabled(track_h):
                z_h = self.h_level(
                    z_h, z_l, attn_mask, cos, sin, attention_mask
                )
            if not track_h:
                z_h = z_h.detach()

        return self.lm_head(z_h)

    def compute_loss(
        self,
        input_ids: Tensor,
        labels: Tensor,
        prefix_lengths: Tensor,
        attention_mask: Tensor,
        bp_steps: Optional[int] = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        logits = self(input_ids, prefix_lengths, attention_mask, bp_steps=bp_steps)
        loss_sum = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        valid = labels.ne(-100)
        token_count = valid.sum().clamp_min(1)
        loss = loss_sum / token_count
        with torch.no_grad():
            predictions = logits.argmax(dim=-1)
            correct = (predictions.eq(labels) & valid).sum()
        return loss, {
            "loss_sum": loss_sum.detach(),
            "token_count": token_count.detach(),
            "correct": correct.detach(),
        }

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def config_dict(self) -> dict:
        return asdict(self.cfg)
