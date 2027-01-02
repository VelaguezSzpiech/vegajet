"""Pure-PyTorch multi-step unrolled depth-K MTP draft model (zero Megatron dependency).

Supports Qwen4 ``blk.40`` MTP and Mistral 5 Nano depth-3 MTP offline training inside
``torchspec-vegajet`` with zero edits to any live engine workspace.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchspec.models.dflash import block_accept_counts


class MTPDepthConfig:
    def __init__(
        self,
        hidden_size: int = 2048,
        intermediate_size: int = 6144,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 4,
        vocab_size: int = 131072,
        depth: int = 3,
        rms_norm_eps: float = 1e-6,
        num_target_layers: int = 1,
        target_hidden_size: int | None = None,
        **_extra,
    ):
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.vocab_size = int(vocab_size)
        self.depth = int(depth)
        self.rms_norm_eps = float(rms_norm_eps)
        self.num_target_layers = int(num_target_layers)
        self.target_hidden_size = int(target_hidden_size if target_hidden_size is not None else hidden_size)

    def to_dict(self) -> dict:
        return {
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "vocab_size": self.vocab_size,
            "depth": self.depth,
            "rms_norm_eps": self.rms_norm_eps,
            "num_target_layers": self.num_target_layers,
            "target_hidden_size": self.target_hidden_size,
        }


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight.float()).to(dt)


class _MTPBlock(nn.Module):
    def __init__(self, cfg: MTPDepthConfig):
        super().__init__()
        self.h = cfg.num_attention_heads
        self.h_kv = cfg.num_key_value_heads
        self.hd = cfg.hidden_size // self.h
        self.in_norm = _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.q_proj = nn.Linear(cfg.hidden_size, self.h * self.hd, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.h_kv * self.hd, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.h_kv * self.hd, bias=False)
        self.o_proj = nn.Linear(self.h * self.hd, cfg.hidden_size, bias=False)
        self.mlp_norm = _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        n = self.in_norm(x)
        q = self.q_proj(n).view(b, s, self.h, self.hd).transpose(1, 2)
        k = self.k_proj(n).view(b, s, self.h_kv, self.hd).transpose(1, 2)
        v = self.v_proj(n).view(b, s, self.h_kv, self.hd).transpose(1, 2)
        if self.h != self.h_kv:
            rep = self.h // self.h_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(b, s, d))
        m = self.mlp_norm(x)
        return x + self.down_proj(F.silu(self.gate_proj(m)) * self.up_proj(m))


class MTPDepthDraftModel(nn.Module):
    """Shared-layer unrolled depth-K MTP drafter."""

    def __init__(self, config: MTPDepthConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_target_layers = config.num_target_layers
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.enorm = _RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.hnorm = _RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.eh_proj = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        self.layer = _MTPBlock(config)
        self.final_norm = _RMSNorm(config.hidden_size, config.rms_norm_eps)

    def freeze_embedding(self) -> None:
        self.embed_tokens.weight.requires_grad_(False)

    def step(self, prev_hidden: torch.Tensor, next_tok_ids: torch.Tensor) -> torch.Tensor:
        e = self.embed_tokens(next_tok_ids).to(prev_hidden.dtype)
        fused = self.eh_proj(torch.cat([self.enorm(e), self.hnorm(prev_hidden)], dim=-1))
        return self.final_norm(self.layer(fused))


class MTPDepthModel(nn.Module):
    """Multi-step unrolled depth-K MTP training wrapper matching VegaJetOfflineTrainer."""

    def __init__(
        self,
        draft_model: MTPDepthDraftModel,
        *,
        depth: int = 3,
        loss_decay_gamma: float = 2.0,
        ce_loss_alpha: float = 0.2,
        l1_loss_alpha: float = 0.8,
    ):
        super().__init__()
        self.draft_model = draft_model
        self.depth = int(depth)
        self.loss_decay_gamma = float(loss_decay_gamma)
        self.ce_loss_alpha = float(ce_loss_alpha)
        self.l1_loss_alpha = float(l1_loss_alpha)

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states_list: List[torch.Tensor],
        loss_mask: torch.Tensor,
        lm_head_weight: torch.Tensor,
        last_hidden_states: Optional[torch.Tensor] = None,
    ):
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        dtype = lm_head_weight.dtype
        k_depth = min(self.depth, max(1, seq_len - 2))
        span = seq_len - k_depth - 1
        if span <= 0:
            zero = lm_head_weight.new_zeros((), dtype=torch.float32)
            z_k = torch.zeros(self.depth, device=device)
            return zero, zero, z_k, z_k, z_k, {}, (zero, zero)

        h = (last_hidden_states if last_hidden_states is not None else hidden_states_list[-1])[:, :span, :].to(dtype)
        loss_num = lm_head_weight.new_zeros((), dtype=torch.float32)
        loss_den = lm_head_weight.new_zeros((), dtype=torch.float32)

        ce_pp, acc_pp, cnt_pp = [], [], []
        correct_slots, valid_slots = [], []

        for d in range(k_depth):
            # Depth d predicts token at pos + d + 2 conditioned on token at pos + d + 1
            in_toks = input_ids[:, d + 1 : d + 1 + span]
            tgt_toks = input_ids[:, d + 2 : d + 2 + span]
            valid = loss_mask[:, d + 2 : d + 2 + span] > 0.5
            h = self.draft_model.step(h, in_toks)
            logits = F.linear(h, lm_head_weight)

            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt_toks.reshape(-1), reduction="none").view(bsz, span)
            decay = float(torch.exp(torch.tensor(-d / max(self.loss_decay_gamma, 1e-6)))) if self.loss_decay_gamma > 0 else 1.0
            w = valid.float() * decay
            term = self.ce_loss_alpha * ce
            if self.l1_loss_alpha > 0 and last_hidden_states is not None:
                tgt_h = last_hidden_states[:, d + 1 : d + 1 + span, :].to(dtype)
                tgt_logits = F.linear(tgt_h, lm_head_weight)
                l1 = (torch.softmax(logits.float(), dim=-1) - torch.softmax(tgt_logits.float(), dim=-1)).abs().sum(dim=-1)
                term = term + self.l1_loss_alpha * l1

            loss_num = loss_num + (term * w).sum()
            loss_den = loss_den + w.sum()

            with torch.no_grad():
                corr = (logits.argmax(dim=-1) == tgt_toks) & valid
                cnt = valid.float().sum()
                cnt_pp.append(cnt)
                ce_pp.append((ce * valid.float()).sum() / cnt.clamp(min=1.0))
                acc_pp.append(corr.float().sum() / cnt.clamp(min=1.0))
                correct_slots.append(corr)
                valid_slots.append(valid)

        loss = loss_num / loss_den.clamp(min=1e-6)
        with torch.no_grad():
            loss_pp = torch.stack(ce_pp)
            acc_t = torch.stack(acc_pp)
            cnt_t = torch.stack(cnt_pp)
            acc = (acc_t * cnt_t).sum() / cnt_t.sum().clamp(min=1.0)
            corr_all = torch.stack(correct_slots, dim=-1)
            val_all = torch.stack(valid_slots, dim=-1)
            comps = {"accept_counts": block_accept_counts(corr_all, val_all)}
        return loss, acc, loss_pp, acc_t, cnt_t, comps, (loss_num, loss_den.detach())
