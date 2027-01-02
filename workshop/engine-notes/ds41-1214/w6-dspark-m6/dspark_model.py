"""Exact DSpark byte accounting + calibrated 3x MI50 roofline for DeepSeek-V4.1-Flash-1214.

Byte counts are derived from the module shapes of inference/model.py (Linear / ParallelEmbedding / ParallelHead / Gate /
Expert / DSparkBlock) and config.json, with the storage formats the checkpoint uses:
  Linear default dtype fp8_e4m3 + ue8m0 scale per 32x32 block;  routed experts fp4 e2m1 (2/byte) + ue8m0 scale per 32 along K;
  wo_a bf16 (convert.py dequantises it);  norms / gate / embeddings bf16;  hc_*_fn fp32.
The mtp.* checkpoint shards (44-46) are NOT on disk yet, so nothing here is read from them: it is shape arithmetic.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

CFG = json.load(open("$MNT/e/models-test/deepseek-v4.1-flash-1214/inference/config.json"))


@dataclass
class Dims:
    dim: int = CFG["dim"]; vocab: int = CFG["vocab_size"]; inter: int = CFG["moe_inter_dim"]
    n_layers: int = CFG["n_layers"]; n_mtp: int = CFG["n_mtp_layers"]; block: int = CFG["dspark_block_size"]
    n_heads: int = CFG["n_heads"]; head_dim: int = CFG["head_dim"]; q_lora: int = CFG["q_lora_rank"]
    o_groups: int = CFG["o_groups"]; o_lora: int = CFG["o_lora_rank"]; hc: int = CFG["hc_mult"]
    rank: int = CFG["dspark_markov_rank"]; d_experts: int = CFG["dspark_n_routed_experts"]; d_topk: int = CFG["dspark_n_activated_experts"]
    m_experts: int = CFG["n_routed_experts"]; m_topk: int = CFG["n_activated_experts"]
    n_target: int = len(CFG["dspark_target_layer_ids"])


def fp8(o, i):   # weight + ue8m0 32x32 scales
    return o * i + math.ceil(o / 32) * math.ceil(i / 32)


def fp4(o, i):   # packed e2m1 + ue8m0 per 32 along K
    return o * i // 2 + o * (i // 32)


def attn_parts(d: Dims):
    hd = d.n_heads * d.head_dim
    p = dict(wq_a=fp8(d.q_lora, d.dim), wq_b=fp8(hd, d.q_lora), wkv=fp8(d.head_dim, d.dim),
             wo_a=d.o_groups * d.o_lora * (hd // d.o_groups) * 2,   # bf16, no scales
             wo_b=fp8(d.dim, d.o_groups * d.o_lora))
    small = d.n_heads * 4 + d.q_lora * 2 + d.head_dim * 2 + 2 * d.dim * 2
    return p, small


def layer_parts(d: Dims, n_experts: int):
    a, small = attn_parts(d)
    mix = (2 + d.hc) * d.hc
    hc = 2 * (mix * d.hc * d.dim * 4) + 2 * (mix * 4 + 3 * 4)
    gate = n_experts * d.dim * 2 + 2 * n_experts * 4
    expert = 2 * fp4(d.inter, d.dim) + fp4(d.dim, d.inter)
    shared = 2 * fp8(d.inter, d.dim) + fp8(d.dim, d.inter)
    return dict(attn=sum(a.values()), attn_detail=a, attn_small=small, hc=hc, gate=gate, expert=expert,
                routed=n_experts * expert, shared=shared)


def footprint(d: Dims = Dims()):
    L = layer_parts(d, d.d_experts)
    main_proj = fp8(d.dim, d.dim * d.n_target) + d.dim * 2
    markov_embed = d.vocab * d.rank * 2
    markov_head = d.vocab * d.rank * 2
    conf = (d.dim + d.rank) * 2
    final_norm = d.dim * 2
    per_layer_dense = L["attn"] + L["attn_small"] + L["hc"] + L["gate"] + L["shared"]
    total = d.n_mtp * (per_layer_dense + L["routed"]) + main_proj + markov_embed + markov_head + conf + final_norm
    return dict(layer=L, main_proj=main_proj, markov_embed=markov_embed, markov_head=markov_head, conf=conf,
                per_layer_dense=per_layer_dense, total=total, dense_total=d.n_mtp * per_layer_dense + main_proj + conf + final_norm,
                routed_total=d.n_mtp * L["routed"], lm_head=d.vocab * d.dim * 2, embed=d.vocab * d.dim * 2)


def split_rows(n, p):
    b, r = divmod(n, p)
    return [b + (1 if i < r else 0) for i in range(p)]


def per_gpu(d: Dims = Dims(), ranks=3, layout="ep_tp"):
    """layout 'ep_tp' (recommended): routed experts expert-parallel (128 -> 43/43/42), dense weights split TP across
    ranks (heads/rows), Markov embed replicated (any rank may need any id), Markov head + lm_head vocab-sharded.
    layout 'ep_rep': experts EP, all dense replicated."""
    F = footprint(d)
    exp_split = split_rows(d.d_experts, ranks)
    out = []
    vs = split_rows(d.vocab, ranks)
    for r in range(ranks):
        routed = d.n_mtp * exp_split[r] * F["layer"]["expert"]
        dense = F["dense_total"] / ranks if layout == "ep_tp" else F["dense_total"]
        mk = F["markov_embed"] + vs[r] * d.rank * 2
        out.append(dict(rank=r, experts=exp_split[r], routed=routed, dense=dense, markov=mk, total=routed + dense + mk,
                        vocab_rows=vs[r], lm_head_shard=vs[r] * d.dim * 2))
    return out


# ------------------------------------------------------------------------------------- expected unique experts
def unique_experts(n_experts, topk, m_tokens, rho=0.0):
    """E[#distinct experts] for m tokens each picking topk of n uniformly w/o replacement; rho in [0,1] interpolates to
    perfectly correlated routing (all tokens pick the same topk)."""
    u = n_experts * (1.0 - (1.0 - topk / n_experts) ** m_tokens)
    return topk + (u - topk) * (1.0 - rho)


def draft_step_reads(d: Dims = Dims(), n_steps=None, rho=0.0, include_lm_head=True):
    """HBM bytes read by ONE drafter step (block of `block` tokens in flight, all weights read once = weight-major).
    Returns breakdown in bytes summed over all GPUs (sharding does not change the total, replication would)."""
    F = footprint(d)
    n_steps = d.block if n_steps is None else n_steps
    U = unique_experts(d.d_experts, d.d_topk, d.block, rho)
    L = F["layer"]
    per_layer = dict(attn=L["attn"] + L["attn_small"], hc=L["hc"], gate=L["gate"], shared=L["shared"], routed=U * L["expert"])
    out = {k: d.n_mtp * v for k, v in per_layer.items()}
    out["main_proj"] = F["main_proj"]
    out["markov_head"] = n_steps * d.vocab * d.rank * 2
    out["markov_embed_rows"] = n_steps * d.rank * 2
    out["lm_head"] = F["lm_head"] if include_lm_head else 0       # shared with the main model: base logits for the block
    out["conf"] = F["conf"]
    out["U"] = U
    out["total"] = sum(v for k, v in out.items() if k != "U")
    return out


def verify_reads(M, d: Dims = Dims(), rho=0.0):
    """HBM bytes read by the main-model verifier at width M (weight-major union, weights read once per step)."""
    a, small = attn_parts(d)
    mix = (2 + d.hc) * d.hc
    hc = 2 * (mix * d.hc * d.dim * 4)
    gate = d.m_experts * d.dim * 2
    expert = 2 * fp4(d.inter, d.dim) + fp4(d.dim, d.inter)
    shared = 2 * fp8(d.inter, d.dim) + fp8(d.dim, d.inter)
    U = unique_experts(d.m_experts, d.m_topk, M, rho)
    non_expert = sum(a.values()) + small + hc + gate + shared
    per_layer = non_expert + U * expert
    return dict(U=U, non_expert_layer=non_expert, expert=expert, per_layer=per_layer, layers=d.n_layers * per_layer,
                lm_head=d.vocab * d.dim * 2, total=d.n_layers * per_layer + d.vocab * d.dim * 2)


# -------------------------------------------------------------------------------------------- roofline
# Calibration constants measured on THIS rig by the Genesis tree (cited; none measured on this model):
CAL = dict(
    hbm_gbs=841.4,          # warm HBM2 read per MI50, TP=3, 200 W / 1140 MHz   (docs/RIG_POLICY.md calibration 2026-12-11, THEORY.md)
    hbm_peak_gbs=955.4,     # peak pure stream, 480 WGs                         (THEORY.md)
    ar_fixed_us=2.5,        # BAR0 all-reduce tile fit: t = 2.5 us + bytes / 8.7 GB/s (ds-m6-verify-superopt/SUMMARY.md s0)
    ar_gbs=8.7,
    gap_us_per_layer=19.0,  # dispatch gaps ~0.80 ms / 42 layers (4 boundaries x 4.7 us)  (same document)
    ranks=3,
)


def t_ar_us(M, d: Dims = Dims(), cal=CAL):
    return cal["ar_fixed_us"] + (M * d.dim * 2) / (cal["ar_gbs"] * 1e3)       # fp16 wire


def t_verify_ms(M, d: Dims = Dims(), rho=0.0, cal=CAL):
    v = verify_reads(M, d, rho)
    mem = v["total"] / (cal["ranks"] * cal["hbm_gbs"] * 1e9)
    comm = d.n_layers * 2 * t_ar_us(M, d, cal) * 1e-6
    gaps = d.n_layers * cal["gap_us_per_layer"] * 1e-6
    return (mem + comm + gaps) * 1e3, dict(mem=mem * 1e3, comm=comm * 1e3, gaps=gaps * 1e3, bytes=v["total"], U=v["U"])


def t_draft_ms(d: Dims = Dims(), n_steps=None, rho=0.0, cal=CAL):
    n_steps = d.block if n_steps is None else n_steps
    r = draft_step_reads(d, n_steps, rho)
    mem = r["total"] / (cal["ranks"] * cal["hbm_gbs"] * 1e9)
    comm = d.n_mtp * 2 * t_ar_us(d.block, d, cal) * 1e-6 + n_steps * 2 * 2.0e-6      # layer ARs + per-step 8 B BAR0 exchange (~2 us each way)
    gaps = d.n_mtp * cal["gap_us_per_layer"] * 1e-6 + n_steps * 2 * 4.7e-6          # step + resolve launches
    return (mem + comm + gaps) * 1e3, dict(mem=mem * 1e3, comm=comm * 1e3, gaps=gaps * 1e3, bytes=r["total"], U=r["U"])


def solve_geometric_a(tau, block):
    """per-position conditional acceptance a with tau = 1 + a + a^2 + ... + a^block."""
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        t = sum(mid ** k for k in range(block + 1))
        lo, hi = (mid, hi) if t < tau else (lo, mid)
    return (lo + hi) / 2


def truncated_stats(tau, block, p_min=0.65, kappa=4.0, n=400000, seed=0):
    """Monte-Carlo of per-token confidence truncation.  Model: position i has true conditional acceptance p_i ~ Beta(kappa*a,
    kappa*(1-a)) (a chosen so the untruncated tau matches), the confidence head is calibrated (sigmoid(conf) = p_i) -- an
    ASSUMPTION; the reference repo defines no consumer.  Returns dict(tau, keep_pmf[1..block])."""
    import numpy as np
    rng = np.random.default_rng(seed)
    a = solve_geometric_a(tau, block)
    p = rng.beta(kappa * a, kappa * (1 - a), size=(n, block))
    cut = p < p_min
    first = np.where(cut.any(1), cut.argmax(1), block)
    keep = np.clip(first, 1, block)                               # min_keep = 1 => M >= 2
    acc = rng.random((n, block)) < p
    ok = np.cumprod(acc, axis=1).astype(bool)
    n_acc = np.minimum(ok.sum(1), keep)
    pmf = np.bincount(keep, minlength=block + 1)[1:] / n
    return dict(tau=float(n_acc.mean() + 1.0), keep_pmf=pmf.tolist())


def full_stats(tau, block, kappa=4.0, n=400000, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    a = solve_geometric_a(tau, block)
    p = rng.beta(kappa * a, kappa * (1 - a), size=(n, block))
    ok = np.cumprod(rng.random((n, block)) < p, axis=1)
    return float(ok.sum(1).mean() + 1.0)


def step_time_ms(keep_pmf, d: Dims = Dims(), rho=0.0, cal=CAL):
    """Expected wall time of one speculative step = E_keep[ verify(M = 1+keep) + draft(keep Markov steps) ]."""
    tv = td = 0.0
    for k, pk in enumerate(keep_pmf, start=1):
        tv += pk * t_verify_ms(1 + k, d, rho, cal)[0]
        td += pk * t_draft_ms(d, k, rho, cal)[0]
    return tv + td, tv, td


def speed_table(taus=(2.5, 3.0, 3.5, 4.0, 4.5), rho=0.0, p_min=0.65, d: Dims = Dims(), cal=CAL):
    raw_ms = t_verify_ms(1, d, rho, cal)[0]                       # M=1 raw step (no drafter)
    rows = []
    for tau in taus:
        full_pmf = [0.0] * (d.block - 1) + [1.0]
        t_full, tv_full, td_full = step_time_ms(full_pmf, d, rho, cal)
        tr = truncated_stats(tau, d.block, p_min)
        t_tr, tv_tr, td_tr = step_time_ms(tr["keep_pmf"], d, rho, cal)
        mbar = 1 + sum(k * p for k, p in enumerate(tr["keep_pmf"], start=1))
        rows.append(dict(tau=tau, raw_tps=1e3 / raw_ms, full_ms=t_full, full_tps=tau * 1e3 / t_full, full_speedup=tau * raw_ms / t_full,
                         tau_tr=tr["tau"], mbar=mbar, tr_ms=t_tr, tr_tps=tr["tau"] * 1e3 / t_tr, tr_speedup=tr["tau"] * raw_ms / t_tr,
                         expert_bound=tau * unique_experts(d.m_experts, d.m_topk, 1, 0) / unique_experts(d.m_experts, d.m_topk, d.block + 1, rho)))
    return raw_ms, rows


def breakeven_tau(rho=0.0, d: Dims = Dims(), cal=CAL):
    raw = t_verify_ms(1, d, rho, cal)[0]
    t = t_verify_ms(d.block + 1, d, rho, cal)[0] + t_draft_ms(d, d.block, rho, cal)[0]
    return t / raw


if __name__ == "__main__":
    d = Dims()
    F = footprint(d)
    print(json.dumps({k: v for k, v in F.items() if not isinstance(v, dict)}, indent=1))
