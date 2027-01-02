# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from dataclasses import dataclass
from functools import lru_cache
import os

import torch
import torch._dynamo as dynamo
import torch._inductor.config as inductor_config
import torch.nn.functional as F
from torch.nn.attention.flex_attention import (
    BlockMask,
    create_block_mask,
    flex_attention,
    or_masks,
)
from transformers.utils import is_torchdynamo_compiling


def use_sdpa_block_attention(device: torch.device | str | None = None) -> bool:
    """Use exact chunked PyTorch SDPA instead of Triton FlexAttention on ROCm/CPU or by env."""
    backend = os.environ.get("TORCHSPEC_ATTENTION_BACKEND", "auto").strip().lower()
    if backend == "sdpa":
        return True
    if backend == "flex":
        return False
    if getattr(torch.version, "hip", None) is not None:
        return True
    if device is not None and torch.device(device).type != "cuda":
        return True
    return False


@dataclass(frozen=True)
class SDPADFlashBlockMask:
    """Exact block-causal attention descriptor for chunked PyTorch SDPA."""

    anchor_positions: torch.Tensor
    block_keep_mask: torch.Tensor
    ctx_len: int
    block_size: int
    is_causal: bool = False
    sliding_window: int | None = None
    chunk_blocks: int = 32


def _repeat_kv_heads(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h_kv, s, d = x.shape
    return x[:, :, None, :, :].expand(b, h_kv, n_rep, s, d).reshape(b, h_kv * n_rep, s, d)


def sdpa_dflash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_mask: SDPADFlashBlockMask,
    *,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """Exact chunked SDPA equivalent of DFlash/DFlash2/DSpark FlexAttention.

    Matches `_create_dflash_mask_mod` bit-for-bit while bounding mask memory to
    `O(chunk_blocks * block_size * (max_ctx + chunk_blocks * block_size))` and
    handling invalid blocks cleanly without softmax NaNs in forward or backward.
    """
    bsz, n_heads, draft_len, head_dim = query.shape
    n_kv_heads = key.shape[1]
    if n_heads != n_kv_heads:
        if n_heads % n_kv_heads != 0:
            raise ValueError(f"n_heads={n_heads} not divisible by n_kv_heads={n_kv_heads}")
        rep = n_heads // n_kv_heads
        key = _repeat_kv_heads(key, rep)
        value = _repeat_kv_heads(value, rep)

    ctx_len = block_mask.ctx_len
    bs = block_mask.block_size
    n_blocks = block_mask.anchor_positions.shape[1]
    chunk_blocks = max(1, int(os.environ.get("TORCHSPEC_SDPA_CHUNK_BLOCKS", block_mask.chunk_blocks)))
    device = query.device

    k_ctx_full = key[:, :, :ctx_len, :]
    v_ctx_full = value[:, :, :ctx_len, :]
    k_draft_full = key[:, :, ctx_len:, :]
    v_draft_full = value[:, :, ctx_len:, :]

    out_chunks = []
    for b0 in range(0, n_blocks, chunk_blocks):
        b1 = min(b0 + chunk_blocks, n_blocks)
        nb = b1 - b0
        q_start, q_end = b0 * bs, b1 * bs
        q_chunk = query[:, :, q_start:q_end, :]

        anc = block_mask.anchor_positions[:, b0:b1]  # [B, nb]
        keep = block_mask.block_keep_mask[:, b0:b1]  # [B, nb]

        # Every valid block in [b0, b1) only attends to context < anchor_pos.
        # Keep at least 1 context slot (when ctx_len > 0) so shapes stay non-empty.
        if ctx_len > 0:
            valid_anc = torch.where(keep, anc, torch.zeros_like(anc))
            max_ctx = int(valid_anc.max().item())
            max_ctx = min(ctx_len, max(max_ctx, 1))
            k_ctx = k_ctx_full[:, :, :max_ctx, :]
            v_ctx = v_ctx_full[:, :, :max_ctx, :]
        else:
            max_ctx = 0
            k_ctx = k_ctx_full[:, :, :0, :]
            v_ctx = v_ctx_full[:, :, :0, :]

        k_dr = k_draft_full[:, :, q_start:q_end, :]
        v_dr = v_draft_full[:, :, q_start:q_end, :]
        k_chunk = torch.cat([k_ctx, k_dr], dim=2)
        v_chunk = torch.cat([v_ctx, v_dr], dim=2)

        q_len_c = nb * bs
        q_idx = torch.arange(q_len_c, device=device)
        q_blk = q_idx // bs  # [q_len_c]
        q_off = q_idx % bs  # [q_len_c]
        q_anc = anc[:, q_blk]  # [B, q_len_c]
        q_keep = keep[:, q_blk]  # [B, q_len_c]

        # Context mask: [B, q_len_c, max_ctx]
        if max_ctx > 0:
            kv_ctx_idx = torch.arange(max_ctx, device=device).view(1, 1, max_ctx)
            mask_ctx = kv_ctx_idx < q_anc.unsqueeze(-1)
            if block_mask.sliding_window is not None:
                q_pos = (q_anc + q_off.unsqueeze(0)).unsqueeze(-1)
                mask_ctx = mask_ctx & ((q_pos - kv_ctx_idx) < block_mask.sliding_window)
        else:
            mask_ctx = torch.zeros((bsz, q_len_c, 0), dtype=torch.bool, device=device)

        # Intra-block draft mask: [B, q_len_c, q_len_c]
        kv_dr_blk = q_blk.unsqueeze(0)  # [1, q_len_c]
        mask_dr = q_blk.unsqueeze(1) == kv_dr_blk  # [q_len_c, q_len_c]
        if block_mask.is_causal:
            mask_dr = mask_dr & (q_off.unsqueeze(0) <= q_off.unsqueeze(1))
        if block_mask.sliding_window is not None:
            mask_dr = mask_dr & ((q_off.unsqueeze(1) - q_off.unsqueeze(0)).abs() < block_mask.sliding_window)
        mask_dr = mask_dr.unsqueeze(0).expand(bsz, -1, -1)

        mask = torch.cat([mask_ctx, mask_dr], dim=-1)  # [B, q_len_c, max_ctx + q_len_c]
        mask = mask & q_keep.unsqueeze(-1)

        # Prevent all-False rows on invalid blocks (which would cause NaN in softmax backward):
        # unmask key 0 for invalid rows, then zero out those output rows after SDPA.
        empty_row = ~mask.any(dim=-1, keepdim=True)
        if empty_row.any():
            safe_col = torch.zeros_like(mask)
            safe_col[..., 0] = True
            mask = mask | (empty_row & safe_col)

        attn_c = F.scaled_dot_product_attention(
            q_chunk,
            k_chunk,
            v_chunk,
            attn_mask=mask.unsqueeze(1),
            dropout_p=0.0,
            is_causal=False,
            scale=scale,
        )
        if not q_keep.all():
            attn_c = attn_c * q_keep.unsqueeze(1).unsqueeze(-1).to(attn_c.dtype)
        out_chunks.append(attn_c)

    return torch.cat(out_chunks, dim=2)

# DFlash's block-causal mask generates different mask_mod closures per step
# (varying anchor positions), causing frequent recompilation. Raise the limit
# to avoid constant re-tracing.
try:
    dynamo.config.recompile_limit = 128
except AttributeError:
    dynamo.config.cache_size_limit = 128

# Without ATEN fallback, inductor's GEMM autotuner can fail with
# NoValidChoicesError during FlexAttention backward (Issue 10).
if "ATEN" not in getattr(inductor_config, "max_autotune_gemm_backends", ""):
    inductor_config.max_autotune_gemm_backends = "ATEN,TRITON"


# Reference Implementation https://github.com/huggingface/transformers/blob/main/src/transformers/integrations/flex_attention.py
class WrappedFlexAttention:
    """
    We are doing a singleton class so that flex attention is compiled once when it's first called.
    """

    _instance = None
    _is_flex_compiled = False
    _compiled_flex_attention = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            # Create a new instance if one doesn't already exist
            cls._instance = super().__new__(cls)
        return cls._instance

    @torch.compiler.disable(recursive=False)
    def __init__(self):
        """
        Initialize or update the singleton instance.
        """
        if not self._is_flex_compiled:
            self._compiled_flex_attention = torch.compile(
                flex_attention,
            )
            self._is_flex_compiled = True

    def __call__(self):
        return self._compiled_flex_attention


def compile_friendly_flex_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    **kwargs,
) -> torch.Tensor:
    block_mask = kwargs.get("block_mask")
    if isinstance(block_mask, SDPADFlashBlockMask):
        return sdpa_dflash_attention(
            query,
            key,
            value,
            block_mask,
            scale=kwargs.get("scale"),
            enable_gqa=bool(kwargs.get("enable_gqa", False)),
        )
    # First call initialise singleton wrapper object, second call invokes the object method to return compiled flex attention
    # Do not use compiled version if already compiling forward (it raises issues)
    flex_attention_compiled = (
        WrappedFlexAttention()() if not is_torchdynamo_compiling() else flex_attention
    )
    return flex_attention_compiled(
        query,
        key,
        value,
        **kwargs,
    )


_compiled_create_block_mask = None


def compile_friendly_create_block_mask(
    mask_mod,
    B,
    H,
    Q_LEN,
    KV_LEN,
    device,
    BLOCK_SIZE: "int | tuple[int, int]" = 128,
):
    """Create a BlockMask, compiling the builder when the shape allows it.

    DFlash rebuilds its BlockMask every step, and building it eagerly dominates the
    attention it saves: at ctx 4096 the eager build is 5.4ms against ~1.5ms for the
    attention itself. Compiling the builder is the documented way to speed it up.

    torch.compile of ``create_block_mask`` fails when the whole mask fits in one block
    (Q_LEN <= 128 and KV_LEN <= 128), so that case stays eager. DFlash is far above it —
    Q_LEN is ``num_anchors * block_size``.
    """
    global _compiled_create_block_mask

    if Q_LEN <= 128 and KV_LEN <= 128:
        return create_block_mask(mask_mod, B, H, Q_LEN, KV_LEN, device, BLOCK_SIZE=BLOCK_SIZE)

    if _compiled_create_block_mask is None:
        _compiled_create_block_mask = torch.compile(create_block_mask, dynamic=True)

    return _compiled_create_block_mask(
        mask_mod,
        B,
        H,
        Q_LEN,
        KV_LEN,
        device,
        BLOCK_SIZE=BLOCK_SIZE,
    )


def generate_eagle3_mask(Q_LEN: int, KV_LEN: int, lck: int = 0):
    """Eagle3 causal+suffix mask_mod.

    Note: to support packed sequences (multiple variable-length samples
    concatenated into one row), seq_lengths must be passed in here so the
    mask can clamp causal and suffix clauses to per-sample boundaries; for
    the current single-sample-per-row case the legacy seq_lengths clauses
    are tautological on every valid q row and are omitted.
    """

    def causal_mask(b, h, q_idx, kv_idx):
        return q_idx >= kv_idx

    def suffix_mask(b, h, q_idx, kv_idx):
        return (kv_idx >= Q_LEN) & ((kv_idx - q_idx) % Q_LEN == 0)

    mask_mod = or_masks(causal_mask, suffix_mask)
    mask_mod.__name__ = f"eagle3_mask_Q_{Q_LEN}_KV_{KV_LEN}_lck_{lck}"
    return mask_mod


def _build_eagle3_block_mask_tensors(
    Q_LEN: int,
    KV_LEN: int,
    B: int,
    H: int,
    Q_BS: int,
    KV_BS: int,
    device: torch.device,
):
    """Return Eagle3 BlockMask tensors as 8 tensors (kv-dir + q-dir, partial + full).

    Returns (in BlockMask layout order):
        kv_num, kv_idx, full_kv_num, full_kv_idx,
        q_num,  q_idx,  full_q_num,  full_q_idx

    Split out from BlockMask wrapping so it can be torch.compile'd: BlockMask
    carries Python-side closures and cannot be a compiled-graph return value.

    Supports rectangular Q×KV block sizes (FA4 Blackwell uses Q_BS=256, KV_BS=128).
    Requires KV_BS to divide Q_BS so each Q-block aligns to an integer number of
    KV-blocks (the only configuration FA4 emits today).

    Block classification:
      Causal region (kv < Q_LEN):
        * Strictly below diagonal (kj < qi*r) -> FULL (all True, skip mask_mod)
        * Diagonal slab (kj in [qi*r, (qi+1)*r)) -> PARTIAL (lower-triangular)
        * Above diagonal -> empty (omitted)
      Suffix region (kv >= Q_LEN), one round per Q_LEN cols:
        * Per round, Q-block qi has r PARTIAL blocks (one per BK-slot within Q-block).
        * Suffix blocks are never FULL (mask is at most a thin diagonal).
    """
    r = Q_BS // KV_BS  # KV-blocks per Q-block (1 on Hopper, 2 on Blackwell SM100+)
    n_q = Q_LEN // Q_BS
    n_kv = KV_LEN // KV_BS
    n_kv_causal = Q_LEN // KV_BS  # KV-blocks covering the first (causal) round
    n_rounds = KV_LEN // Q_LEN

    # ---- KV direction (forward iteration: per Q-block, list KV-blocks) -----
    # Both partial and full kv_indices must be width n_kv -- this is what FA4
    # BlockSparseTensorsTorch + flex_attention's create_block_mask emit; FA4's
    # infer_block_sparse_expected_shapes asserts on it explicitly.  Only the
    # first kv_num/full_kv_num entries per row are read; the rest are padding.
    qi = torch.arange(n_q, device=device, dtype=torch.int32)
    qi_b = qi.unsqueeze(1)
    col_kv = torch.arange(n_kv, device=device, dtype=torch.int32).unsqueeze(0)

    # FULL: kj in [0, qi*r) (causal-below-diagonal).
    full_kv_num_1d = (qi * r).to(torch.int32)
    full_kv_idx_2d = torch.where(
        col_kv < full_kv_num_1d.unsqueeze(1),
        col_kv.expand(n_q, n_kv),
        torch.zeros_like(col_kv).expand(n_q, n_kv),
    )

    # PARTIAL: r diagonal + r * (n_rounds - 1) suffix per Q-block.
    # Round s in [0, n_rounds): kj in [qi*r + s*n_kv_causal, (qi+1)*r + s*n_kv_causal).
    partial_count = r * n_rounds
    s_b = col_kv // r  # which round
    sub_b = col_kv % r  # offset within round
    kv_idx_2d = torch.where(
        col_kv < partial_count,
        qi_b * r + sub_b + s_b * n_kv_causal,
        torch.zeros_like(col_kv).expand(n_q, n_kv),
    )
    kv_num_1d = torch.full((n_q,), partial_count, dtype=torch.int32, device=device)

    # ---- Q direction (backward iteration: per KV-block, list Q-blocks) -----
    # Same n_q-wide padding for FA4 backward block-sparsity.
    kj = torch.arange(n_kv, device=device, dtype=torch.int32)
    kj_b = kj.unsqueeze(1)
    col_q = torch.arange(n_q, device=device, dtype=torch.int32).unsqueeze(0)
    is_causal_kj = kj < n_kv_causal

    # PARTIAL: every kj has exactly 1 partial Q-block (the diagonal Q-block).
    #   Causal kj: qi = kj // r.
    #   Suffix kj: qi = (kj % n_kv_causal) // r.
    q_idx_diag = torch.where(is_causal_kj, kj // r, (kj % n_kv_causal) // r)
    q_idx_2d = torch.where(
        col_q == 0,
        q_idx_diag.unsqueeze(1).expand(n_kv, n_q),
        torch.zeros_like(col_q).expand(n_kv, n_q),
    )
    q_num_1d = torch.ones(n_kv, dtype=torch.int32, device=device)

    # FULL: causal kj has (n_q - 1 - kj//r) full Q-blocks (qi > kj//r); suffix has 0.
    diag_qi = kj_b // r
    full_q_num_per_causal = (n_q - 1) - (kj // r)
    full_q_num_1d = torch.where(is_causal_kj, full_q_num_per_causal, torch.zeros_like(kj)).to(
        torch.int32
    )
    full_q_idx_2d = torch.where(
        col_q < full_q_num_1d.unsqueeze(1),
        diag_qi + 1 + col_q,
        torch.zeros_like(col_q).expand(n_kv, n_q),
    )

    # flex_attention iterates these directly; force contiguous storage.
    def _expand_1d(t):
        return t.unsqueeze(0).unsqueeze(0).expand(B, H, -1).contiguous()

    def _expand_2d(t):
        return t.unsqueeze(0).unsqueeze(0).expand(B, H, -1, -1).contiguous()

    return (
        _expand_1d(kv_num_1d),
        _expand_2d(kv_idx_2d),
        _expand_1d(full_kv_num_1d),
        _expand_2d(full_kv_idx_2d),
        _expand_1d(q_num_1d),
        _expand_2d(q_idx_2d),
        _expand_1d(full_q_num_1d),
        _expand_2d(full_q_idx_2d),
    )


# dynamic=True so KV_LEN growing per TTT step doesn't recompile; inductor's
# persistent cache amortises the one-off compile across runs.
_compiled_build_tensors = None


@torch.compiler.disable(recursive=False)
def _get_compiled_build_tensors():
    global _compiled_build_tensors
    if _compiled_build_tensors is None:
        _compiled_build_tensors = torch.compile(
            _build_eagle3_block_mask_tensors,
            dynamic=True,
            fullgraph=True,
        )
    return _compiled_build_tensors


def _normalize_block_size(BLOCK_SIZE) -> tuple[int, int]:
    """Accept BLOCK_SIZE as int or (Q_BS, KV_BS) tuple; return (Q_BS, KV_BS)."""
    if isinstance(BLOCK_SIZE, int):
        return BLOCK_SIZE, BLOCK_SIZE
    Q_BS, KV_BS = BLOCK_SIZE
    return int(Q_BS), int(KV_BS)


def build_eagle3_block_mask(
    Q_LEN: int,
    KV_LEN: int,
    B: int = 1,
    H: int = 1,
    device: torch.device = "cuda",
    BLOCK_SIZE: "int | tuple[int, int]" = 128,
) -> "BlockMask":
    """Build Eagle3 BlockMask analytically -- O(num_blocks) memory and time.

    create_block_mask materialises the full (Q_LEN, KV_LEN) boolean grid
    (~112 GB at Q=49K, KV=245K). This builds the sparse kv/q indices
    directly from the known Eagle3 structure (causal first round + diagonal
    suffix rounds), so peak memory drops to a few MB.

    Requires Q_LEN multiple of Q_BS, KV_LEN multiple of KV_BS, KV_BS dividing
    Q_BS, and KV_LEN a multiple of Q_LEN.  ``BLOCK_SIZE`` accepts either an
    int (square Q_BS=KV_BS) or a ``(Q_BS, KV_BS)`` tuple (FA4 Blackwell uses
    256x128).  Use ``eagle3_block_mask`` for the dispatching wrapper that falls
    back to create_block_mask otherwise.

    Populates both PARTIAL (kv_*/q_*) and FULL (full_kv_*/full_q_*) block
    tensors so flex_attention and FA4 BlockSparseTensorsTorch can both fast-path
    fully-causal-below-diagonal blocks (skip mask_mod evaluation).
    """
    Q_BS, KV_BS = _normalize_block_size(BLOCK_SIZE)
    assert Q_LEN % Q_BS == 0 and KV_LEN % KV_BS == 0
    assert Q_BS % KV_BS == 0, f"Q_BS ({Q_BS}) must be a multiple of KV_BS ({KV_BS})"
    assert KV_LEN % Q_LEN == 0, (
        "build_eagle3_block_mask requires KV_LEN to be a multiple of Q_LEN; "
        f"got Q_LEN={Q_LEN}, KV_LEN={KV_LEN}"
    )

    # Skip the compiled path when nested inside another torch.compile graph.
    builder = (
        _build_eagle3_block_mask_tensors
        if is_torchdynamo_compiling()
        else _get_compiled_build_tensors()
    )
    kv_num, kv_idx, full_kv_num, full_kv_idx, q_num, q_idx, full_q_num, full_q_idx = builder(
        Q_LEN, KV_LEN, B, H, Q_BS, KV_BS, device
    )

    def mask_mod(b, h, q, kv):
        causal = (kv < Q_LEN) & (q >= kv)
        suffix = (kv >= Q_LEN) & ((kv - q) % Q_LEN == 0)
        return causal | suffix

    return BlockMask(
        seq_lengths=(Q_LEN, KV_LEN),
        kv_num_blocks=kv_num,
        kv_indices=kv_idx,
        full_kv_num_blocks=full_kv_num,
        full_kv_indices=full_kv_idx,
        q_num_blocks=q_num,
        q_indices=q_idx,
        full_q_num_blocks=full_q_num,
        full_q_indices=full_q_idx,
        BLOCK_SIZE=(Q_BS, KV_BS),
        mask_mod=mask_mod,
    )


def _make_eagle3_block_mask(
    Q_LEN: int,
    KV_LEN: int,
    *,
    B: int = 1,
    H: int = 1,
    device: torch.device = "cuda",
    BLOCK_SIZE: "int | tuple[int, int]" = 128,
    lck: int = 0,
) -> "BlockMask":
    """Eagle3 block-mask dispatcher -- analytical when possible, fallback otherwise.

    Eagle3 training appends one full Q_LEN-sized round per step, so in normal
    training the analytical builder's preconditions
    ``(Q_LEN % Q_BS == 0 and KV_LEN % KV_BS == 0 and KV_LEN % Q_LEN == 0)``
    always hold.  The create_block_mask fallback only triggers for tests/edge
    cases (tiny sequence lengths, non-aligned shapes), where its O(Q*KV)
    memory cost is irrelevant.

    Args:
        Q_LEN: query length (current round).
        KV_LEN: total KV length (cached + current).
        B: batch size for the BlockMask (broadcast-friendly when 1).
        H: head count for the BlockMask (broadcast-friendly when 1).
        device: target device.
        BLOCK_SIZE: flex_attention block size; ``int`` (square) or
            ``(Q_BS, KV_BS)`` tuple.  FA4 Blackwell SM100+ uses ``(256, 128)``.
            Defaults to 128 (square).
        lck: number of completed rounds; only used to name the fallback
            mask_mod for debug clarity.

    Returns:
        A flex_attention BlockMask implementing the Eagle3 causal+suffix
        pattern.
    """
    Q_BS, KV_BS = _normalize_block_size(BLOCK_SIZE)
    use_analytical = (
        Q_LEN % Q_BS == 0 and KV_LEN % KV_BS == 0 and Q_BS % KV_BS == 0 and KV_LEN % Q_LEN == 0
    )
    if use_analytical:
        return build_eagle3_block_mask(
            Q_LEN=Q_LEN,
            KV_LEN=KV_LEN,
            B=B,
            H=H,
            device=device,
            BLOCK_SIZE=(Q_BS, KV_BS),
        )

    # Fallback for non-aligned shapes (typically only seen in tests).
    # TODO: Remove the usage of uncompiled create_block_mask after
    # https://github.com/pytorch/pytorch/issues/160018
    creator = create_block_mask if Q_LEN <= 128 else compile_friendly_create_block_mask
    return creator(
        mask_mod=generate_eagle3_mask(Q_LEN=Q_LEN, KV_LEN=KV_LEN, lck=lck),
        B=B,
        H=H,
        Q_LEN=Q_LEN,
        KV_LEN=KV_LEN,
        device=device,
        BLOCK_SIZE=(Q_BS, KV_BS),
    )


@lru_cache(maxsize=128)
def _cached_eagle3_block_mask(
    Q_LEN: int,
    KV_LEN: int,
    B: int,
    H: int,
    device: str,
    Q_BS: int,
    KV_BS: int,
    lck: int,
) -> "BlockMask":
    return _make_eagle3_block_mask(
        Q_LEN=Q_LEN,
        KV_LEN=KV_LEN,
        B=B,
        H=H,
        device=torch.device(device),
        BLOCK_SIZE=(Q_BS, KV_BS),
        lck=lck,
    )


def eagle3_block_mask(
    Q_LEN: int,
    KV_LEN: int,
    *,
    B: int = 1,
    H: int = 1,
    device: torch.device = "cuda",
    BLOCK_SIZE: "int | tuple[int, int]" = 128,
    lck: int = 0,
) -> "BlockMask":
    """Return a cached, read-only Eagle3 block mask for a sequence shape."""
    Q_BS, KV_BS = _normalize_block_size(BLOCK_SIZE)
    if is_torchdynamo_compiling():
        return _make_eagle3_block_mask(
            Q_LEN=Q_LEN,
            KV_LEN=KV_LEN,
            B=B,
            H=H,
            device=device,
            BLOCK_SIZE=(Q_BS, KV_BS),
            lck=lck,
        )

    resolved_device = torch.device(device)
    if resolved_device.type == "cuda" and resolved_device.index is None:
        resolved_device = torch.device("cuda", torch.cuda.current_device())
    return _cached_eagle3_block_mask(
        Q_LEN,
        KV_LEN,
        B,
        H,
        str(resolved_device),
        Q_BS,
        KV_BS,
        lck,
    )
