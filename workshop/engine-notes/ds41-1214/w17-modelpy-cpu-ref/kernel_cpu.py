"""Pure-PyTorch CPU stand-in for DeepSeek-V4.1 `inference/kernel.py` (tilelang, GPU only).

Written independently, op by op, against $MNT/e/models-test/deepseek-v4.1-flash-1214/inference/kernel.py.
Exports exactly what model.py imports:
    act_quant, fp4_act_quant, fp8_gemm, fp4_gemm, sparse_attn, hc_split_sinkhorn
Inject with:  sys.modules['kernel'] = kernel_cpu   (before `import model`).

Rounding conventions copied from the kernels:
  * all intermediate math in fp32, scales stored as fp32 / e8m0 / e4m3 exactly like the kernels
  * fp8 / fp4 casts are round-to-nearest-even with saturation (CUDA satfinite behaviour)
  * GEMMs accumulate per K block (32 or 128) in fp32 and add the scaled block result sequentially,
    like `C_local_accum += C_local * sa * sb` in the kernels
  * sparse_attn replays the 64-wide online-softmax block loop, including the bf16 rounding of P
    before the P@V product (acc_s_cast is BF16 in the kernel) while sum_exp uses the fp32 P.
"""
from typing import Optional

import torch

# Test hook: when True the two bf16 *storage* roundings the GPU kernels perform (P before P@V in
# sparse_attn, the bf16 C tile / bf16 O tile) are skipped and fp32 is returned, so the algorithmic
# structure can be compared against float64 references at 1e-6. Always False for model runs.
EXACT_FP32 = False

FP8_MAX = 448.0
FP4_MAX = 6.0

# value table of e2m1 codes 0..7 (sign bit = 8)
_FP4_MAG = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
_FP4_TABLE = torch.cat([_FP4_MAG, -_FP4_MAG])  # code 8 is -0.0 -> 0.0 here, numerically identical
# RNE decision boundaries between adjacent magnitudes and whether a tie goes to the upper code
# (ties go to the even code: 0.25->0, 0.75->2, 1.25->2, 1.75->4, 2.5->4, 3.5->6, 5.0->6)
_FP4_BOUNDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)
_FP4_TIE_UP = torch.tensor([False, True, False, True, False, True, False])


# ---------------------------------------------------------------------------------------------
# bit tricks (kernel.py: fast_log2_ceil / fast_pow2 / fast_round_scale)
# ---------------------------------------------------------------------------------------------
def _fast_log2_ceil(x: torch.Tensor) -> torch.Tensor:
    bits = x.contiguous().view(torch.int32)
    exp_x = (bits >> 23) & 0xFF
    man = bits & ((1 << 23) - 1)
    return exp_x - 127 + (man != 0).to(torch.int32)


def _fast_pow2(e: torch.Tensor) -> torch.Tensor:
    return ((e + 127) << 23).to(torch.int32).view(torch.float32)


def _fast_round_scale(amax: torch.Tensor, inv: float) -> torch.Tensor:
    inv32 = torch.tensor(inv, dtype=torch.float32)
    return _fast_pow2(_fast_log2_ceil(amax * inv32))


def _to_fp8_e4m3(v: torch.Tensor) -> torch.Tensor:
    """fp32 -> e4m3fn with saturation (clamp first: torch's cast gives NaN on overflow)."""
    return v.clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)


def _fp4_round(v: torch.Tensor) -> torch.Tensor:
    """fp32 (already clamped to +-6) -> e2m1 *code* (uint8 0..15), round-to-nearest-even."""
    a = v.abs()
    code = torch.zeros(a.shape, dtype=torch.uint8)
    for b, up in zip(_FP4_BOUNDS.tolist(), _FP4_TIE_UP.tolist()):
        code += ((a >= b) if up else (a > b)).to(torch.uint8)
    neg = (v < 0) & (code != 0)  # -0 never produced by the hardware path for exact zeros; keep sign for nonzero
    return code | (neg.to(torch.uint8) << 3)


def _fp4_decode(code: torch.Tensor) -> torch.Tensor:
    return _FP4_TABLE[code.long()]


# ---------------------------------------------------------------------------------------------
# act_quant   (act_quant_kernel)
# ---------------------------------------------------------------------------------------------
def act_quant(
    x: torch.Tensor,
    block_size: int = 128,
    scale_fmt: Optional[str] = None,
    scale_dtype: torch.dtype = torch.float32,
    inplace: bool = False,
):
    N = x.size(-1)
    assert N % block_size == 0
    z = x.contiguous()
    xf = z.float().view(-1, N // block_size, block_size)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    amax = torch.clamp(amax, min=1e-4)  # T.max(amax, 1e-4)
    fp8_max_inv = 1.0 / FP8_MAX
    if scale_fmt is not None:  # round_scale -> power of two
        s = _fast_round_scale(amax, fp8_max_inv)
    else:
        s = amax * torch.tensor(fp8_max_inv, dtype=torch.float32)
    q = _to_fp8_e4m3(xf / s)
    if inplace:
        y = (q.float() * s).to(z.dtype).view(z.shape)
        x.copy_(y)
        return x
    y = q.view(z.shape)
    sc = s.squeeze(-1).view(*z.shape[:-1], N // block_size)
    sc = sc.to(scale_dtype) if scale_dtype != torch.float32 else sc
    return y, sc


# ---------------------------------------------------------------------------------------------
# fp4_act_quant   (fp4_quant_kernel)
# ---------------------------------------------------------------------------------------------
def fp4_act_quant(
    x: torch.Tensor,
    block_size: int = 32,
    inplace: bool = False,
    scale_dtype: torch.dtype = torch.float8_e8m0fnu,
):
    assert scale_dtype in (torch.float8_e8m0fnu, torch.float8_e4m3fn)
    N = x.size(-1)
    assert N % block_size == 0
    z = x.contiguous()
    xf = z.float().view(-1, N // block_size, block_size)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    if scale_dtype == torch.float8_e4m3fn:
        amax = torch.clamp(amax, min=6 * 2.0**-9)
        # s = float(cast_fp8(amax / 6))
        s = _to_fp8_e4m3(amax / FP4_MAX).float()
    else:
        amax = torch.clamp(amax, min=6 * 2.0**-126)
        s = _fast_round_scale(amax, 1.0 / FP4_MAX)
    code = _fp4_round(torch.clamp(xf / s, -FP4_MAX, FP4_MAX))
    if inplace:
        y = (_fp4_decode(code) * s).to(z.dtype).view(z.shape)
        x.copy_(y)
        return x
    flat = code.view(*z.shape[:-1], N)
    packed = (flat[..., 0::2] | (flat[..., 1::2] << 4)).contiguous()  # low nibble = first element
    y = packed.view(torch.float4_e2m1fn_x2)
    sc = s.squeeze(-1).view(*z.shape[:-1], N // block_size).to(scale_dtype)
    return y, sc


# ---------------------------------------------------------------------------------------------
# GEMMs   (fp8_gemm_kernel / fp4_gemm_kernel)
# ---------------------------------------------------------------------------------------------
def _blocked_gemm(a_f: torch.Tensor, b_f: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor, bk: int):
    """a_f [M,K] fp32 (fp8 values), b_f [N,K] fp32, sa [M,K/bk], sb [N,K/bk] (already expanded to rows).
    acc += (A_blk @ B_blk^T) * sa * sb, sequentially over K blocks, fp32."""
    M, K = a_f.shape
    N = b_f.shape[0]
    nk = K // bk
    acc = torch.zeros(M, N, dtype=torch.float32)
    a3 = a_f.view(M, nk, bk).transpose(0, 1)  # [nk, M, bk]
    b3 = b_f.view(N, nk, bk).permute(1, 2, 0)  # [nk, bk, N]
    chunk = 16
    for k0 in range(0, nk, chunk):
        part = torch.bmm(a3[k0 : k0 + chunk].contiguous(), b3[k0 : k0 + chunk].contiguous())  # [c, M, N]
        for j in range(part.size(0)):
            k = k0 + j
            acc += part[j] * sa[:, k : k + 1] * sb[:, k].unsqueeze(0)
    return acc


def fp8_gemm(
    a: torch.Tensor,
    a_s: torch.Tensor,
    b: torch.Tensor,
    b_s: torch.Tensor,
    scale_dtype: torch.dtype = torch.float32,
    block_size: int = 128,
) -> torch.Tensor:
    assert a.is_contiguous() and b.is_contiguous()
    assert a_s.is_contiguous() and b_s.is_contiguous()
    assert block_size in (32, 128)
    K = a.size(-1)
    M = a.numel() // K
    N = b.size(0)
    assert K % block_size == 0
    assert a_s.numel() == M * (K // block_size)
    assert b_s.shape == ((N + block_size - 1) // block_size, K // block_size)
    sb = b_s.float().repeat_interleave(block_size, dim=0)[:N]  # scales_b[(n)//group, k]
    acc = _blocked_gemm(a.view(M, K).float(), b.float(), a_s.view(M, -1).float(), sb, block_size)
    # kernel stores to a bf16 C tile
    out = acc if EXACT_FP32 else acc.to(torch.bfloat16).to(torch.get_default_dtype())
    return out.view(*a.size()[:-1], N)


# byte -> (even-k value, odd-k value); low nibble is the first element along K (same as convert.py)
_FP4_PAIR = torch.stack([_FP4_TABLE[torch.arange(256) & 0x0F], _FP4_TABLE[(torch.arange(256) >> 4) & 0x0F]], dim=-1)


def _fp4_unpack(b: torch.Tensor) -> torch.Tensor:
    """[N, K/2] float4_e2m1fn_x2 -> [N, K] fp32."""
    return _FP4_PAIR[b.view(torch.uint8).long()].flatten(-2)


def fp4_gemm(
    a: torch.Tensor,
    a_s: torch.Tensor,
    b: torch.Tensor,
    b_s: torch.Tensor,
    scale_dtype: torch.dtype = torch.float32,
    act_block_size: int = 128,
) -> torch.Tensor:
    assert a.is_contiguous() and b.is_contiguous()
    assert a_s.is_contiguous() and b_s.is_contiguous()
    K = a.size(-1)
    M = a.numel() // K
    N = b.size(0)
    assert act_block_size in (32, 128)
    assert K % act_block_size == 0
    assert a_s.numel() == M * (K // act_block_size)
    assert b_s.shape == (N, K // 32)
    n_sub = act_block_size // 32
    sa = a_s.view(M, -1).float().repeat_interleave(n_sub, dim=1)  # scales_a[m, k // n_sub]
    # kernel casts fp4 -> fp32 -> fp8 (exact for e2m1 values) before the fp8 x fp8 GEMM
    b_f = _fp4_unpack(b)  # e2m1 values are exact in e4m3, so the fp4->fp8 cast is the identity
    acc = _blocked_gemm(a.view(M, K).float(), b_f, sa, b_s.float(), 32)
    out = acc if EXACT_FP32 else acc.to(torch.bfloat16).to(torch.get_default_dtype())
    return out.view(*a.size()[:-1], N)


# ---------------------------------------------------------------------------------------------
# sparse_attn   (sparse_attn_kernel)
# ---------------------------------------------------------------------------------------------
def sparse_attn(q: torch.Tensor, kv: torch.Tensor, attn_sink: torch.Tensor, topk_idxs: torch.Tensor, softmax_scale: float):
    b, m, h, d = q.shape
    n = kv.size(1)
    topk = topk_idxs.size(-1)
    block = 64
    qf = q.float()  # [b,m,h,d]
    kvf = kv.float()  # [b,n,d]
    scale = torch.tensor(softmax_scale if softmax_scale is not None else (1.0 / d) ** 0.5, dtype=torch.float32)
    idx_all = topk_idxs.long()
    scores_max = torch.full((b, m, h), -1e30, dtype=torch.float32)
    sum_exp = torch.zeros(b, m, h, dtype=torch.float32)
    acc_o = torch.zeros(b, m, h, d, dtype=torch.float32)
    bidx = torch.arange(b).view(b, 1, 1)
    for t0 in range(0, topk, block):
        idxs = idx_all[:, :, t0 : t0 + block]  # [b,m,c]
        valid = idxs != -1
        safe = torch.where(valid, idxs, torch.zeros_like(idxs))
        kvb = kvf[bidx, safe]  # [b,m,c,d]
        kvb = kvb * valid.unsqueeze(-1)  # invalid slots are zero rows
        s = torch.where(valid, 0.0, -torch.inf).unsqueeze(2).expand(b, m, h, idxs.size(-1)).clone()
        s = s + torch.einsum("bmhd,bmcd->bmhc", qf, kvb)  # gemm accumulates onto the mask
        s = s * scale
        prev = scores_max
        scores_max = torch.maximum(prev, s.amax(dim=-1))
        scores_scale = torch.exp(prev - scores_max)
        p = torch.exp(s - scores_max.unsqueeze(-1))
        sum_exp = sum_exp * scores_scale + p.sum(dim=-1)
        p_bf16 = p if EXACT_FP32 else p.to(torch.bfloat16).float()  # acc_s_cast is BF16
        acc_o = acc_o * scores_scale.unsqueeze(-1) + torch.einsum("bmhc,bmcd->bmhd", p_bf16, kvb)
    sum_exp = sum_exp + torch.exp(attn_sink.float().view(1, 1, h) - scores_max)
    o = acc_o / sum_exp.unsqueeze(-1)
    # kernel output tensor is empty_like(q): bf16 in the model (rounded to bf16 by the O tile)
    return o if EXACT_FP32 else o.to(torch.bfloat16).to(q.dtype)


# ---------------------------------------------------------------------------------------------
# hc_split_sinkhorn   (hc_split_sinkhorn_kernel)
# ---------------------------------------------------------------------------------------------
def hc_split_sinkhorn(
    mixes: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor, hc_mult: int = 4, sinkhorn_iters: int = 20, eps: float = 1e-6
):
    b, s, _ = mixes.size()
    hc = hc_mult
    mx = mixes.float().reshape(-1, (2 + hc) * hc)
    sc = hc_scale.float()
    base = hc_base.float()
    pre = torch.sigmoid(mx[:, :hc] * sc[0] + base[:hc]) + eps
    post = 2 * torch.sigmoid(mx[:, hc : 2 * hc] * sc[1] + base[hc : 2 * hc])
    comb = (mx[:, 2 * hc :] * sc[2] + base[2 * hc :]).view(-1, hc, hc)
    # comb = softmax(-1) + eps
    comb = torch.exp(comb - comb.amax(dim=-1, keepdim=True))
    comb = comb / comb.sum(dim=-1, keepdim=True) + eps
    # comb = comb / (comb.sum(-2) + eps)
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre.view(b, s, hc).contiguous(), post.view(b, s, hc).contiguous(), comb.view(b, s, hc, hc).contiguous()
