"""Shared INT8 Row-Quantized BAR0 AllReduce + AcceptMoE Tail Budgeting + W4 Dense Repack.

Implements the reusable mathematical contracts for Architectural Barrier #3:
  - ``int8_row_quantize`` / ``int8_row_dequantize`` / ``simulate_int8_allreduce``:
    2x PCIe Gen3 x8 wire-traffic reduction (matching proven ``M5N_INT8_ROWS=1`` KL ~0.0017).
  - ``AcceptMoEBudget``: confidence-gated top-k expert tail pruning curbing the MoE
    Coupon Collector expert-union blowup on 10-30 concurrent chats.
  - ``w4_dense_repack`` / ``w4_dense_dequant``: opt-in load-time symmetric W4 [-7, 7]
    group-32 dense matrix repacking breaking past the Q8 HBM2 weight floor.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


def int8_row_quantize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row INT8 quantization (127 max abs, FP16 scale per row).

    Returns ``(q_int8, scales_fp16)`` cutting FP16 BAR0 wire traffic by ~2x.
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    amax = np.abs(arr).max(axis=-1, keepdims=True)
    scales = (amax / np.float32(127.0)).astype(np.float16)
    s_f32 = scales.astype(np.float32)
    safe = np.where(s_f32 == 0.0, 1.0, s_f32)
    q = np.where(s_f32 == 0.0, 0.0, np.round(arr / safe))
    q = np.clip(q, -127, 127).astype(np.int8)
    return q, scales.squeeze(-1)


def int8_row_dequantize(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    s = np.asarray(scales, dtype=np.float16).astype(np.float32)
    if s.ndim == q.ndim - 1:
        s = s[..., None]
    return q.astype(np.float32) * s


def simulate_int8_allreduce(rank_tensors: Sequence[np.ndarray]) -> dict:
    """Simulate TP=N BAR0 INT8 row-quantized AllReduce and measure exact error vs FP32 sum."""
    if not rank_tensors:
        raise ValueError("rank_tensors must be non-empty")
    exact_sum = sum(np.asarray(t, dtype=np.float32) for t in rank_tensors)
    quant_sum = np.zeros_like(exact_sum, dtype=np.float32)
    fp16_bytes = 0
    int8_bytes = 0
    for t in rank_tensors:
        arr = np.asarray(t, dtype=np.float32)
        q, s = int8_row_quantize(arr)
        deq = int8_row_dequantize(q, s).reshape(arr.shape)
        quant_sum += deq
        fp16_bytes += arr.size * 2
        int8_bytes += q.nbytes + s.nbytes

    num = float(np.sum(exact_sum * quant_sum))
    den = float(np.linalg.norm(exact_sum) * np.linalg.norm(quant_sum)) + 1e-12
    cos_sim = num / den
    rel_l2 = float(np.linalg.norm(exact_sum - quant_sum) / (np.linalg.norm(exact_sum) + 1e-12))

    # Softmax KL divergence across last axis (proxy for logit/activation distribution drift)
    p = _softmax(exact_sum)
    q_prob = _softmax(quant_sum)
    kl = float(np.mean(np.sum(p * (np.log(np.clip(p, 1e-12, 1.0)) - np.log(np.clip(q_prob, 1e-12, 1.0))), axis=-1)))

    return {
        "result": quant_sum,
        "cos_sim": round(cos_sim, 6),
        "rel_l2": round(rel_l2, 6),
        "mean_kl": round(kl, 6),
        "fp16_bytes": fp16_bytes,
        "int8_bytes": int8_bytes,
        "wire_reduction": round(fp16_bytes / max(int8_bytes, 1), 3),
    }


def _softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.clip(e.sum(axis=-1, keepdims=True), 1e-12, None)


@dataclass(frozen=True)
class AcceptMoEBudget:
    """Confidence-gated top-k tail pruning to curb multi-chat MoE Coupon Collector blowup."""

    min_experts: int = 2
    tail_ratio_threshold: float = 0.20  # drop expert i if w_i < tau * w_0 (for i >= min_experts)
    high_conf_top1_mass: float = 0.45  # only prune tail when top-1 normalized weight >= this

    def prune_batch(
        self, expert_ids: np.ndarray, expert_weights: np.ndarray
    ) -> dict:
        """Prune low-weight tail experts per token in a [B, top_k] routing batch."""
        ids = np.asarray(expert_ids, dtype=np.int64)
        w = np.asarray(expert_weights, dtype=np.float32)
        if ids.shape != w.shape or ids.ndim != 2:
            raise ValueError("Expected 2D [B, top_k] expert_ids and expert_weights")
        bsz, top_k = ids.shape
        # Sort descending per token
        order = np.argsort(-w, axis=-1)
        ids_s = np.take_along_axis(ids, order, axis=-1)
        w_s = np.take_along_axis(w, order, axis=-1)
        w_norm = w_s / np.clip(w_s.sum(axis=-1, keepdims=True), 1e-12, None)

        keep = np.ones((bsz, top_k), dtype=bool)
        for b in range(bsz):
            if w_norm[b, 0] < self.high_conf_top1_mass:
                continue
            cutoff = self.tail_ratio_threshold * w_norm[b, 0]
            for j in range(self.min_experts, top_k):
                if w_norm[b, j] < cutoff:
                    keep[b, j] = False

        # Renormalize kept weights
        kept_w = np.where(keep, w_s, 0.0)
        kept_w /= np.clip(kept_w.sum(axis=-1, keepdims=True), 1e-12, None)

        orig_unique = len(set(int(x) for x in ids.reshape(-1)))
        pruned_unique = len(set(int(x) for x in ids_s[keep]))
        mass_retained = float(np.mean(np.sum(np.where(keep, w_norm, 0.0), axis=-1)))

        return {
            "expert_ids": ids_s,
            "expert_weights": kept_w,
            "keep_mask": keep,
            "orig_unique_experts": orig_unique,
            "pruned_unique_experts": pruned_unique,
            "unique_reduction_pct": round(100.0 * (orig_unique - pruned_unique) / max(orig_unique, 1), 2),
            "avg_experts_per_tok": round(float(keep.sum(axis=-1).mean()), 3),
            "mean_mass_retained": round(mass_retained, 4),
        }


def w4_dense_repack(weight_f32: np.ndarray, *, group_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Load-time symmetric W4 [-7, 7] group-32 packing (2 nibbles/byte + FP16 scale)."""
    w = np.asarray(weight_f32, dtype=np.float32)
    if w.ndim != 2 or w.shape[1] % group_size != 0 or group_size % 2 != 0:
        raise ValueError(f"Weight shape {w.shape} must be 2D with cols divisible by {group_size}")
    rows, cols = w.shape
    blocks = w.reshape(rows, cols // group_size, group_size)
    amax = np.abs(blocks).max(axis=-1, keepdims=True)
    scales = (amax / np.float32(7.0)).astype(np.float16)
    s_f32 = scales.astype(np.float32)
    safe = np.where(s_f32 == 0.0, 1.0, s_f32)
    q = np.where(s_f32 == 0.0, 0.0, np.round(blocks / safe))
    q = np.clip(q, -7, 7).astype(np.int8)
    # Bias by +8 into unsigned nibble [1..15] (0x8 reserved/unused, matching VegaJet W4 convention)
    u = (q + 8).astype(np.uint8).reshape(rows, cols)
    packed = (u[:, 0::2] & 0x0F) | ((u[:, 1::2] & 0x0F) << 4)
    return packed, scales.squeeze(-1)


def w4_dense_dequant(packed: np.ndarray, scales: np.ndarray, *, group_size: int = 32) -> np.ndarray:
    rows = packed.shape[0]
    cols = packed.shape[1] * 2
    lo = (packed & 0x0F).astype(np.int16) - 8
    hi = ((packed >> 4) & 0x0F).astype(np.int16) - 8
    u = np.empty((rows, cols), dtype=np.float32)
    u[:, 0::2] = lo
    u[:, 1::2] = hi
    s = np.asarray(scales, dtype=np.float16).astype(np.float32)[..., None]
    return (u.reshape(rows, cols // group_size, group_size) * s).reshape(rows, cols)
