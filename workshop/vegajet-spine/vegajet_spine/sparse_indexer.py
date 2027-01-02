"""Shared Two-Stage Coarse-to-Fine 1M Sparse Indexer + Cross-Layer Reuse + StrideKV (s=2).

Solves the 250K-1M linear scan wall across Hy4.1, DS4.1, Qwen4, and future VegaJet engines:
  - Stage 1 (Coarse): Quest channel-wise ``[k_min, k_max]`` block envelopes compute an
    admissible upper bound ``sum_d max(q_d * k_min_d, q_d * k_max_d)`` per coarse block
    (e.g. 64 or 128 tokens), selecting only the top ``coarse_top_blocks``.
  - Stage 2 (Fine): Exact ``q @ k^T`` runs ONLY inside surviving coarse blocks (plus any
    cross-layer ``reuse_mask`` blocks), returning exact ``fine_topk`` token indices.
  - Optional ``StrideKV (stride=2)`` decimates redundant adjacent keys in far context.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class IndexerResult:
    indices: np.ndarray  # [fine_topk] int64 sorted descending by score
    scores: np.ndarray  # [fine_topk] float32
    coarse_blocks_selected: np.ndarray  # [coarse_top_blocks] int64
    evaluated_keys: int
    total_keys: int
    flop_reduction: float


class QuestEnvelopeIndex:
    """Maintains Quest channel-wise [k_min, k_max] envelopes over a KV key cache."""

    def __init__(self, *, block_size: int = 64, stride: int = 1):
        if block_size < 1 or stride < 1:
            raise ValueError("block_size and stride must be >= 1")
        self.block_size = int(block_size)
        self.stride = int(stride)
        self.k_min: np.ndarray | None = None  # [n_blocks, D]
        self.k_max: np.ndarray | None = None  # [n_blocks, D]
        self.keys: np.ndarray | None = None  # [n_eff, D]
        self.orig_positions: np.ndarray | None = None  # [n_eff]
        self.total_keys: int = 0

    def build(self, keys: np.ndarray) -> None:
        """Build coarse block envelopes from ``keys`` of shape ``[S, D]`` (FP32/FP16)."""
        if keys.ndim != 2:
            raise ValueError(f"Expected 2D keys [S, D], got {keys.shape}")
        self.total_keys = int(keys.shape[0])
        k = np.asarray(keys, dtype=np.float32)
        if self.stride > 1:
            self.orig_positions = np.arange(0, self.total_keys, self.stride, dtype=np.int64)
            k = k[self.orig_positions]
        else:
            self.orig_positions = np.arange(self.total_keys, dtype=np.int64)
        self.keys = k
        n_eff, d = k.shape
        n_blocks = math.ceil(n_eff / self.block_size)
        pad = n_blocks * self.block_size - n_eff
        if pad > 0:
            # Pad with the last valid key so envelopes are tight without artificial zeros.
            k_pad = np.concatenate([k, np.repeat(k[-1:], pad, axis=0)], axis=0)
        else:
            k_pad = k
        blocks = k_pad.reshape(n_blocks, self.block_size, d)
        self.k_min = blocks.min(axis=1)
        self.k_max = blocks.max(axis=1)

    def coarse_scores(self, q: np.ndarray) -> np.ndarray:
        """Admissible Quest upper bound per coarse block: sum_d max(q*k_min, q*k_max)."""
        assert self.k_min is not None and self.k_max is not None
        q_f = np.asarray(q, dtype=np.float32).reshape(1, -1)
        hi = np.maximum(q_f * self.k_min, q_f * self.k_max)
        return hi.sum(axis=-1)

    def query(
        self,
        q: np.ndarray,
        *,
        coarse_top_blocks: int = 32,
        fine_topk: int = 512,
        reuse_blocks: np.ndarray | None = None,
        recent_blocks: int = 2,
    ) -> IndexerResult:
        """Run Stage 1 coarse envelope screen + Stage 2 exact fine top-k selection."""
        assert self.keys is not None and self.k_min is not None and self.orig_positions is not None
        n_eff = self.keys.shape[0]
        n_blocks = self.k_min.shape[0]
        q_f = np.asarray(q, dtype=np.float32).reshape(-1)

        if reuse_blocks is not None:
            sel_blocks = np.unique(np.asarray(reuse_blocks, dtype=np.int64))
            sel_blocks = sel_blocks[(sel_blocks >= 0) & (sel_blocks < n_blocks)]
        else:
            c_scores = self.coarse_scores(q_f)
            k_blk = min(n_blocks, max(1, coarse_top_blocks))
            if k_blk >= n_blocks:
                sel_blocks = np.arange(n_blocks, dtype=np.int64)
            else:
                top_b = np.argpartition(c_scores, -k_blk)[-k_blk:]
                sel_blocks = top_b[np.argsort(-c_scores[top_b])]
            if recent_blocks > 0:
                tail = np.arange(max(0, n_blocks - recent_blocks), n_blocks, dtype=np.int64)
                sel_blocks = np.unique(np.concatenate([sel_blocks, tail]))

        # Gather surviving fine key indices
        fine_slices = []
        for b in sel_blocks:
            lo = int(b) * self.block_size
            hi = min(n_eff, lo + self.block_size)
            if hi > lo:
                fine_slices.append(np.arange(lo, hi, dtype=np.int64))
        cand_idx = np.concatenate(fine_slices) if fine_slices else np.empty((0,), dtype=np.int64)

        fine_scores = self.keys[cand_idx] @ q_f
        k_out = min(fine_topk, len(cand_idx))
        if k_out < len(cand_idx):
            part = np.argpartition(fine_scores, -k_out)[-k_out:]
            order = part[np.argsort(-fine_scores[part])]
        else:
            order = np.argsort(-fine_scores)

        out_idx = self.orig_positions[cand_idx[order]]
        out_scores = fine_scores[order]
        # Total dot products = 2 * n_blocks (min+max) + len(cand_idx) vs total_keys
        eff_ops = (2 * n_blocks if reuse_blocks is None else 0) + len(cand_idx)
        flop_red = float(self.total_keys) / max(float(eff_ops), 1.0)
        return IndexerResult(
            indices=out_idx,
            scores=out_scores,
            coarse_blocks_selected=sel_blocks,
            evaluated_keys=len(cand_idx),
            total_keys=self.total_keys,
            flop_reduction=round(flop_red, 3),
        )


def two_stage_select(
    q: np.ndarray,
    keys: np.ndarray,
    *,
    block_size: int = 64,
    coarse_top_blocks: int = 32,
    fine_topk: int = 512,
    stride: int = 1,
    reuse_blocks: np.ndarray | None = None,
) -> IndexerResult:
    idx = QuestEnvelopeIndex(block_size=block_size, stride=stride)
    idx.build(keys)
    return idx.query(
        q,
        coarse_top_blocks=coarse_top_blocks,
        fine_topk=fine_topk,
        reuse_blocks=reuse_blocks,
    )


def screen_kv_recall(
    q: np.ndarray,
    keys: np.ndarray,
    *,
    block_size: int = 64,
    coarse_top_blocks: int = 32,
    fine_topk: int = 512,
    stride: int = 1,
    scale: float | None = None,
) -> dict:
    """CPU screening tool comparing exact brute-force top-k vs Two-Stage Coarse-to-Fine."""
    q_f = np.asarray(q, dtype=np.float32).reshape(-1)
    k_f = np.asarray(keys, dtype=np.float32)
    inv_sqrt_d = (1.0 / math.sqrt(k_f.shape[1])) if scale is None else float(scale)

    exact_scores = (k_f @ q_f) * inv_sqrt_d
    k_eff = min(fine_topk, k_f.shape[0])
    exact_top = np.argpartition(exact_scores, -k_eff)[-k_eff:]
    exact_set = set(int(i) for i in exact_top)

    res = two_stage_select(
        q_f,
        k_f,
        block_size=block_size,
        coarse_top_blocks=coarse_top_blocks,
        fine_topk=k_eff,
        stride=stride,
    )
    approx_set = set(int(i) for i in res.indices)
    recall_at_k = len(exact_set & approx_set) / max(len(exact_set), 1)

    # Attention-mass recall (softmax probability mass captured by selected keys vs exact top-k)
    m = exact_scores.max()
    probs = np.exp(exact_scores - m)
    probs /= probs.sum()
    exact_mass = float(probs[exact_top].sum())
    approx_mass = float(probs[res.indices].sum())
    mass_recall = approx_mass / max(exact_mass, 1e-12)

    return {
        "total_keys": int(k_f.shape[0]),
        "fine_topk": k_eff,
        "block_size": block_size,
        "coarse_top_blocks": coarse_top_blocks,
        "stride": stride,
        "evaluated_keys": res.evaluated_keys,
        "flop_reduction": res.flop_reduction,
        "recall_at_k": round(recall_at_k, 4),
        "attention_mass_recall": round(min(1.0, mass_recall), 4),
    }
