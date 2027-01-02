"""Exact PyTorch implementation of Hy4.1 Flash's DFly2.1 5-layer gated-MLA draft model.

Matches all 91 tensors of ``/srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors``
and the exact forward math of ``hy41_dfly_ref.py``:
  - ``mtp_fusion``: ``eh_proj([rms(e[0])*enorm, rms(h)*hnorm])`` added with ``gate``, ``gate1``, ``gate2``
  - 5 layers of gated MLA with ``learnable_sink_param``, ``linear_gate``, ``post_proj_norm``,
    interleaved RoPE (``rope_theta=1e7``), and SwiGLU MLP
  - ``final_norm``
  - ``logit_correction``: SwiGLU bottleneck (``down_proj`` rank 128) * ``slot_scale[s]`` -> ``out_proj``
  - ``confidence_head``: ``proj([hd[s], low[s]]) + bias``
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchspec.models.dflash import block_accept_counts
from torchspec.models.ops.anchors import sample_anchor_positions


class HY4DFly21Config:
    def __init__(
        self,
        hidden_size: int = 3072,
        num_hidden_layers: int = 5,
        num_attention_heads: int = 32,
        q_lora_rank: int = 1024,
        kv_lora_rank: int = 512,
        qk_nope_head_dim: int = 192,
        qk_rope_head_dim: int = 64,
        v_head_dim: int = 256,
        intermediate_size: int = 9216,
        vocab_size: int = 120832,
        block_size: int = 7,
        mask_token_id: int = 120009,
        rms_norm_eps: float = 1e-5,
        rope_theta: float = 1e7,
        logit_correction_rank: int = 128,
        target_layer_ids: Tuple[int, ...] = (25, 29, 33, 37, 41),
        num_target_layers: int = 5,
        target_hidden_size: int | None = None,
        **_extra,
    ):
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.q_lora_rank = int(q_lora_rank)
        self.kv_lora_rank = int(kv_lora_rank)
        self.qk_nope_head_dim = int(qk_nope_head_dim)
        self.qk_rope_head_dim = int(qk_rope_head_dim)
        self.v_head_dim = int(v_head_dim)
        self.intermediate_size = int(intermediate_size)
        self.vocab_size = int(vocab_size)
        self.block_size = int(block_size)
        self.mask_token_id = int(mask_token_id)
        self.rms_norm_eps = float(rms_norm_eps)
        self.rope_theta = float(rope_theta)
        self.logit_correction_rank = int(logit_correction_rank)
        self.target_layer_ids = tuple(int(x) for x in target_layer_ids)
        self.num_target_layers = int(num_target_layers)
        self.target_hidden_size = int(target_hidden_size if target_hidden_size is not None else hidden_size)

    def to_dict(self) -> dict:
        return {
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "q_lora_rank": self.q_lora_rank,
            "kv_lora_rank": self.kv_lora_rank,
            "qk_nope_head_dim": self.qk_nope_head_dim,
            "qk_rope_head_dim": self.qk_rope_head_dim,
            "v_head_dim": self.v_head_dim,
            "intermediate_size": self.intermediate_size,
            "vocab_size": self.vocab_size,
            "block_size": self.block_size,
            "mask_token_id": self.mask_token_id,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_theta": self.rope_theta,
            "logit_correction_rank": self.logit_correction_rank,
            "target_layer_ids": list(self.target_layer_ids),
            "num_target_layers": self.num_target_layers,
            "target_hidden_size": self.target_hidden_size,
        }


class DFlyRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(dt)


def _apply_hy4_rope(x: torch.Tensor, pos: torch.Tensor, theta: float = 1e7) -> torch.Tensor:
    """Interleaved-pair RoPE -> halves order [cos_part | sin_part], matching hy41_dfly_ref.py."""
    half = x.shape[-1] // 2
    inv = theta ** (-torch.arange(half, device=x.device, dtype=torch.float64) / float(half))
    phi = pos.to(torch.float64).unsqueeze(-1) * inv  # [..., M, half]
    c = torch.cos(phi).to(x.dtype)
    s = torch.sin(phi).to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.cat([a * c - b * s, b * c + a * s], dim=-1)


class DFlyMTPFusion(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.enorm = DFlyRMSNorm(hidden_size, eps)
        self.hnorm = DFlyRMSNorm(hidden_size, eps)
        self.eh_proj = nn.Linear(2 * hidden_size, hidden_size, bias=False)
        self.gate = nn.Parameter(torch.ones(hidden_size))
        self.gate1 = nn.Parameter(torch.ones(hidden_size))
        self.gate2 = nn.Parameter(torch.ones(hidden_size))

    def forward(self, e: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """e: [N, B_blk, D], h: [N, D] -> fused [N, B_blk, D]."""
        f_in = torch.cat([self.enorm(e[:, 0, :]), self.hnorm(h)], dim=-1)
        f = self.eh_proj(f_in)  # [N, D]
        out = e.clone()
        gates = (self.gate, self.gate1, self.gate2)
        for m in range(min(3, out.shape[1])):
            out[:, m, :] = out[:, m, :] + gates[m] * f
        return out


class DFlyGatedMLAAttention(nn.Module):
    def __init__(self, cfg: HY4DFly21Config):
        super().__init__()
        self.cfg = cfg
        self.h = cfg.num_attention_heads
        self.nope = cfg.qk_nope_head_dim
        self.rot = cfg.qk_rope_head_dim
        self.vd = cfg.v_head_dim
        self.lat = cfg.kv_lora_rank
        self.scale = 1.0 / math.sqrt(self.nope + self.rot)

        self.q_a_proj = nn.Linear(cfg.hidden_size, cfg.q_lora_rank, bias=False)
        self.q_a_layernorm = DFlyRMSNorm(cfg.q_lora_rank, cfg.rms_norm_eps)
        self.q_b_proj = nn.Linear(cfg.q_lora_rank, self.h * (self.nope + self.rot), bias=False)

        self.kv_a_proj_with_mqa = nn.Linear(cfg.hidden_size, self.lat + self.rot, bias=False)
        self.kv_a_layernorm = DFlyRMSNorm(self.lat, cfg.rms_norm_eps)
        self.kv_b_proj = nn.Linear(self.lat, self.h * (self.nope + self.vd), bias=False)

        self.learnable_sink_param = nn.Parameter(torch.zeros(self.h))
        self.linear_gate = nn.Linear(cfg.hidden_size, self.h * self.vd, bias=False)
        self.o_proj = nn.Linear(self.h * self.vd, cfg.hidden_size, bias=False)
        self.post_proj_norm = DFlyRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def project_context_kv(self, ctx_h: torch.Tensor, ctx_pos: torch.Tensor) -> torch.Tensor:
        """Convert dense target hidden states [B, S, D] -> compressed MLA cache [B, S, lat+rot]."""
        if ctx_h.shape[-1] == self.lat + self.rot:
            return ctx_h
        kv = self.kv_a_proj_with_mqa(ctx_h)
        lat = self.kv_a_layernorm(kv[..., : self.lat])
        kpe = _apply_hy4_rope(kv[..., self.lat :], ctx_pos, self.cfg.rope_theta)
        return torch.cat([lat, kpe], dim=-1)

    def forward(
        self,
        n: torch.Tensor,
        ctx_kv: torch.Tensor,
        draft_pos: torch.Tensor,
        anchor_pos: torch.Tensor,
    ) -> torch.Tensor:
        """n: [N, M, D], ctx_kv: [N, T, lat+rot], draft_pos: [N, M], anchor_pos: [N]."""
        nb, m, _ = n.shape
        t = ctx_kv.shape[1]

        qr = self.q_a_layernorm(self.q_a_proj(n))
        q = self.q_b_proj(qr).view(nb, m, self.h, self.nope + self.rot)
        q_nope = q[..., : self.nope].transpose(1, 2)  # [N, H, M, nope]
        q_rope = _apply_hy4_rope(
            q[..., self.nope :].transpose(1, 2), draft_pos.unsqueeze(1), self.cfg.rope_theta
        )  # [N, H, M, rot]

        own_kv_raw = self.kv_a_proj_with_mqa(n)
        own_lat = self.kv_a_layernorm(own_kv_raw[..., : self.lat])
        own_kpe = _apply_hy4_rope(own_kv_raw[..., self.lat :], draft_pos, self.cfg.rope_theta)
        own_kv = torch.cat([own_lat, own_kpe], dim=-1)  # [N, M, lat+rot]

        rows = torch.cat([ctx_kv, own_kv], dim=1)  # [N, T+M, lat+rot]
        lat = rows[..., : self.lat]  # [N, T+M, lat]
        kpe = rows[..., self.lat :]  # [N, T+M, rot]

        # Absorbed MLA attention with learnable attention sink (exact hy41_dfly_ref.py math)
        kvb = self.kv_b_proj.weight.view(self.h, self.nope + self.vd, self.lat)
        w_k = kvb[:, : self.nope, :]  # [H, nope, lat]
        w_v = kvb[:, self.nope :, :]  # [H, vd, lat]

        qa = torch.einsum("nhmd,hdl->nhml", q_nope, w_k)  # [N, H, M, lat]
        scores = (
            torch.einsum("nhml,ntl->nhmt", qa.float(), lat.float())
            + torch.einsum("nhmr,ntr->nhmt", q_rope.float(), kpe.float())
        ) * self.scale  # [N, H, M, T+M]

        # Context mask (kv < anchor_pos) + causal intra-block mask
        ctx_idx = torch.arange(t, device=n.device).view(1, 1, 1, t)
        m_ctx = ctx_idx < anchor_pos.view(nb, 1, 1, 1)
        m_blk = torch.tril(torch.ones((m, m), dtype=torch.bool, device=n.device)).view(1, 1, m, m)
        mask = torch.cat([m_ctx.expand(nb, 1, m, t), m_blk.expand(nb, 1, m, m)], dim=-1)
        scores = scores.masked_fill(~mask, float("-inf"))

        sink = self.learnable_sink_param.float().view(1, self.h, 1, 1)
        top = torch.maximum(scores.amax(dim=-1, keepdim=True), sink)
        exp_s = torch.exp(scores - top)
        denom = exp_s.sum(dim=-1, keepdim=True) + torch.exp(sink - top)
        probs = (exp_s / denom).to(n.dtype)

        ctx_lat = torch.einsum("nhmt,ntl->nhml", probs, lat)  # [N, H, M, lat]
        o = torch.einsum("nhml,hvl->nmhv", ctx_lat, w_v).reshape(nb, m, self.h * self.vd)
        gate = torch.sigmoid(self.linear_gate(n))
        y = self.post_proj_norm(self.o_proj(o * gate))
        return y


class DFlyMLP(nn.Module):
    def __init__(self, cfg: HY4DFly21Config):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DFlyDecoderLayer(nn.Module):
    def __init__(self, cfg: HY4DFly21Config):
        super().__init__()
        self.input_layernorm = DFlyRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = DFlyGatedMLAAttention(cfg)
        self.post_attention_layernorm = DFlyRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = DFlyMLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        ctx_kv: torch.Tensor,
        draft_pos: torch.Tensor,
        anchor_pos: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), ctx_kv, draft_pos, anchor_pos)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class DFlyLogitCorrection(nn.Module):
    def __init__(self, cfg: HY4DFly21Config):
        super().__init__()
        self.hidden_norm = DFlyRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.embed_norm = DFlyRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.gate_proj = nn.Linear(2 * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.up_proj = nn.Linear(2 * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.down_proj = nn.Linear(cfg.hidden_size, cfg.logit_correction_rank, bias=False)
        self.out_proj = nn.Linear(cfg.logit_correction_rank, cfg.vocab_size, bias=False)
        self.slot_scale = nn.Parameter(torch.ones(cfg.block_size))

    def forward(
        self, hd: torch.Tensor, prev_embeds: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """hd: [N, M, D], prev_embeds: [N, M, D] -> (low [N, M, rank], delta_logits [N, M, V])."""
        u = torch.cat([self.hidden_norm(hd), self.embed_norm(prev_embeds)], dim=-1)
        low = self.down_proj(F.silu(self.gate_proj(u)) * self.up_proj(u))
        scale = self.slot_scale[: hd.shape[1]].view(1, -1, 1)
        low = low * scale
        delta_logits = self.out_proj(low)
        return low, delta_logits


class DFlyConfidenceHead(nn.Module):
    def __init__(self, cfg: HY4DFly21Config):
        super().__init__()
        self.proj = nn.Linear(cfg.hidden_size + cfg.logit_correction_rank, 1, bias=True)

    def forward(self, hd: torch.Tensor, low: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([hd, low], dim=-1)).squeeze(-1)


class HY4DFly21DraftModel(nn.Module):
    """Exact 91-key PyTorch twin of Hy4.1 Flash's DFly2.1 draft model."""

    def __init__(self, config: HY4DFly21Config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_layers = config.num_hidden_layers
        self.num_target_layers = config.num_target_layers
        self.mask_token_id = config.mask_token_id
        self.target_layer_ids = list(config.target_layer_ids)

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.mtp_fusion = DFlyMTPFusion(config.hidden_size, config.rms_norm_eps)
        self.layers = nn.ModuleList([DFlyDecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.final_norm = DFlyRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.logit_correction = DFlyLogitCorrection(config)
        self.confidence_head = DFlyConfidenceHead(config)

    def freeze_embedding(self) -> None:
        self.embed_tokens.weight.requires_grad_(False)

    def export_vegajet_state_dict(self) -> dict[str, torch.Tensor]:
        """Export exact 91 ``model.dfly_layers.*`` keys matching ``model-00132-of-00132.safetensors``."""
        out: dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            if k == "embed_tokens.weight":
                continue
            if k.startswith("layers."):
                vk = "model.dfly_layers." + k[len("layers.") :]
            else:
                vk = "model.dfly_layers." + k
            out[vk] = v.detach().cpu().contiguous()
        return out

    def load_vegajet_state_dict(self, sd: dict[str, torch.Tensor]) -> Tuple[List[str], List[str]]:
        """Load either internal keys or exact ``model.dfly_layers.*`` safetensors keys."""
        mapped: dict[str, torch.Tensor] = {}
        prefix = "model.dfly_layers."
        for k, v in sd.items():
            if k.startswith(prefix):
                rest = k[len(prefix) :]
                if rest[0].isdigit():
                    mapped["layers." + rest] = v
                else:
                    mapped[rest] = v
            else:
                mapped[k] = v
        res = self.load_state_dict(mapped, strict=False)
        missing = [k for k in res.missing_keys if k != "embed_tokens.weight"]
        return missing, list(res.unexpected_keys)


class HY4DFly21Model(nn.Module):
    """Training wrapper for Hy4.1 DFly2.1 matching VegaJetOfflineTrainer's 7-tuple contract."""

    def __init__(
        self,
        draft_model: HY4DFly21DraftModel,
        *,
        block_size: int = 7,
        num_anchors: int = 512,
        loss_decay_gamma: float = 4.0,
        ce_loss_alpha: float = 0.15,
        l1_loss_alpha: float = 0.85,
        confidence_head_alpha: float = 1.0,
    ):
        super().__init__()
        self.draft_model = draft_model
        self.block_size = block_size
        self.num_anchors = num_anchors
        self.loss_decay_gamma = loss_decay_gamma
        self.ce_loss_alpha = float(ce_loss_alpha)
        self.l1_loss_alpha = float(l1_loss_alpha)
        self.confidence_head_alpha = float(confidence_head_alpha)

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
        bs = self.block_size

        # Sample anchors (keep count bounded on short sequences)
        n_req = min(self.num_anchors, max(1, seq_len - bs))
        anchors, keep_mask = sample_anchor_positions(
            seq_len, loss_mask, n_req, bs, device, deterministic=not self.training
        )  # [B, nb]
        nb = anchors.shape[1]

        # Build context MLA KV caches per draft layer (supports both [B, S, 576] and [B, S, D])
        ctx_pos = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        ctx_kvs = []
        for i, layer in enumerate(self.draft_model.layers):
            src = hidden_states_list[min(i, len(hidden_states_list) - 1)].to(dtype)
            ctx_kvs.append(layer.self_attn.project_context_kv(src, ctx_pos))

        # Flatten [B, nb] -> [B*nb] for batched block execution
        flat_anchors = anchors.reshape(-1)  # [N]
        flat_keep = keep_mask.reshape(-1)  # [N]
        b_idx = torch.arange(bsz, device=device).unsqueeze(1).expand(bsz, nb).reshape(-1)
        n_tot = b_idx.shape[0]

        # Anchor token at slot 0, MASK at slots 1..bs-1
        anc_tok = input_ids[b_idx, flat_anchors.clamp(max=seq_len - 1)]
        block_toks = torch.full(
            (n_tot, bs), self.draft_model.mask_token_id, dtype=torch.long, device=device
        )
        block_toks[:, 0] = anc_tok
        e_blk = self.draft_model.embed_tokens(block_toks).to(dtype)

        # Target last hidden state at anchor - 1 for mtp_fusion
        h_src = last_hidden_states if last_hidden_states is not None else hidden_states_list[-1]
        h_src = h_src.to(dtype)
        h_pos = (flat_anchors - 1).clamp(min=0, max=seq_len - 1)
        h_prev = h_src[b_idx, h_pos]

        x = self.draft_model.mtp_fusion(e_blk, h_prev)
        draft_pos = flat_anchors.unsqueeze(-1) + torch.arange(bs, device=device).unsqueeze(0)

        for i, layer in enumerate(self.draft_model.layers):
            kv_i = ctx_kvs[i][b_idx]  # [N, S, lat+rot]
            x = layer(x, kv_i, draft_pos, flat_anchors)
        hd = self.draft_model.final_norm(x)  # [N, bs, D]

        # Labels: slot j predicts token at anchor + j + 1
        label_pos = flat_anchors.unsqueeze(-1) + torch.arange(1, bs + 1, device=device).unsqueeze(0)
        valid = flat_keep.unsqueeze(-1) & (label_pos < seq_len)
        safe_pos = label_pos.clamp(max=seq_len - 1)
        target_ids = input_ids[b_idx.unsqueeze(-1), safe_pos]  # [N, bs]
        tgt_mask = loss_mask[b_idx.unsqueeze(-1), safe_pos] > 0.5
        eval_bool = (valid & tgt_mask).to(torch.int32).cumprod(dim=-1).bool()
        eval_mask = eval_bool.float()

        # Teacher-forced prev token embeddings for logit_correction
        prev_ids = torch.cat([anc_tok.unsqueeze(-1), target_ids[:, :-1]], dim=-1)
        prev_emb = self.draft_model.embed_tokens(prev_ids).to(dtype)
        low, delta_logits = self.draft_model.logit_correction(hd, prev_emb)
        base_logits = F.linear(hd, lm_head_weight)
        logits = base_logits + delta_logits  # [N, bs, V]

        # Decay weights exp(-k/gamma)
        k_idx = torch.arange(bs, device=device).view(1, bs)
        decay = (
            torch.exp(-k_idx.float() / self.loss_decay_gamma)
            if self.loss_decay_gamma > 0
            else torch.ones_like(k_idx, dtype=torch.float32)
        )
        w_mask = eval_mask * decay
        local_den = w_mask.sum()

        ce_per_tok = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), target_ids.reshape(-1), reduction="none"
        ).view(n_tot, bs)
        ce_num = (ce_per_tok * w_mask).sum()

        l1_num = logits.new_zeros((), dtype=torch.float32)
        accept_rate = None
        if (self.l1_loss_alpha > 0 or self.confidence_head_alpha > 0) and last_hidden_states is not None:
            tgt_h_pos = (safe_pos - 1).clamp(min=0)
            aligned_h = last_hidden_states.to(dtype)[b_idx.unsqueeze(-1), tgt_h_pos]
            tgt_logits = F.linear(aligned_h, lm_head_weight)
            p_draft = torch.softmax(logits.float(), dim=-1)
            p_tgt = torch.softmax(tgt_logits.float(), dim=-1)
            l1_tok = (p_draft - p_tgt).abs().sum(dim=-1)
            if self.l1_loss_alpha > 0:
                l1_num = (l1_tok * w_mask).sum()
            accept_rate = (1.0 - 0.5 * l1_tok).clamp(0.0, 1.0)

        conf_num = logits.new_zeros((), dtype=torch.float32)
        if self.confidence_head_alpha > 0 and accept_rate is not None:
            conf_pred = self.draft_model.confidence_head(hd, low).float()
            conf_num = (
                F.binary_cross_entropy_with_logits(conf_pred, accept_rate.detach(), reduction="none")
                * w_mask
            ).sum()

        loss_num = (
            self.ce_loss_alpha * ce_num
            + self.l1_loss_alpha * l1_num
            + self.confidence_head_alpha * conf_num
        )
        loss = loss_num / local_den.clamp(min=1e-6)

        with torch.no_grad():
            preds = logits.argmax(dim=-1)
            correct = (preds == target_ids) & eval_bool
            count_pp = eval_mask.sum(dim=0)
            safe_cpp = count_pp.clamp(min=1.0)
            loss_pp = (ce_per_tok * eval_mask).sum(dim=0) / safe_cpp
            acc_pp = correct.float().sum(dim=0) / safe_cpp
            acc = correct.float().sum() / eval_mask.sum().clamp(min=1e-6)
            comps = {
                "ce_loss": (ce_num.detach(), local_den.detach()),
                "l1_loss": (l1_num.detach(), local_den.detach()),
                "confidence_loss": (conf_num.detach(), local_den.detach()),
                "accept_counts": block_accept_counts(correct, eval_bool),
            }

        return loss, acc, loss_pp, acc_pp, count_pp, comps, (loss_num, local_den.detach())
