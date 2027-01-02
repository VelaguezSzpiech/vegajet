"""Independent numpy (fp32) reference of the DeepSeek-V4.1-Flash-1214 DSpark drafter.

Written from the semantics of inference/model.py (DSparkBlock / DSparkAttention / DSparkMarkovHead /
DSparkConfidenceHead / Block / MoE / Gate), NOT by importing it, so that test_dspark_parity.py can compare
the two.  Everything is parameterised by DSparkCfg (no hard-coded 1214 constants).

Also holds the pieces the reference repo does NOT implement (its README: "nothing calls forward_spec"):
  * greedy and sampled speculative acceptance
  * confidence-threshold truncation (-> verifier width M = 1 + n_keep, 2..block_size+1)
  * 3-way vocab-sharded "tropical" (max, argmax) reduction with an order-preserving u64 key
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------------------- config
@dataclass
class DSparkCfg:
    dim: int = 5120
    vocab: int = 129280
    n_heads: int = 64
    head_dim: int = 512
    rope_dim: int = 64
    q_lora: int = 1280
    o_groups: int = 8
    o_lora: int = 1024
    window: int = 128
    hc_mult: int = 4
    hc_iters: int = 20
    hc_eps: float = 1e-6
    norm_eps: float = 1e-20
    rope_theta: float = 10000.0
    moe_inter: int = 2304
    n_experts: int = 128            # dspark_n_routed_experts
    top_k: int = 3                  # dspark_num_experts_per_tok
    route_scale: float = 1.5
    swiglu_limit: float = 10.0
    gate_temp: float = 1.0
    n_layers_main: int = 40         # backbone depth (DSpark layer ids start here)
    n_mtp: int = 3                  # num_nextn_predict_layers
    block_size: int = 5             # dspark_block_size
    markov_rank: int = 256          # dspark_markov_rank
    noise_id: int = 128799
    target_layers: tuple = (37, 38, 39)


# ------------------------------------------------------------------------------------ primitives
def rmsnorm(x, w, eps):
    x = x.astype(np.float32)
    return (w * (x / np.sqrt((x * x).mean(-1, keepdims=True) + eps))).astype(np.float32)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.logaddexp(0.0, x)


def rope_tables(rd, n, theta):
    f = 1.0 / (theta ** (np.arange(0, rd, 2, dtype=np.float32) / rd))
    ang = np.outer(np.arange(n, dtype=np.float32), f)
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def rope_tail(x, cos, sin, rd, inverse=False):
    """rotate adjacent (even, odd) pairs of the last rd dims. x [s, d] or [s, h, d]; cos/sin [s, rd/2]."""
    t = x[..., -rd:]
    a, b = t[..., 0::2], t[..., 1::2]
    c, s = (cos, sin) if x.ndim == 2 else (cos[:, None, :], sin[:, None, :])
    if inverse:
        s = -s
    y = x.copy()
    y[..., -rd:][..., 0::2] = a * c - b * s
    y[..., -rd:][..., 1::2] = a * s + b * c
    return y


def hc_split_sinkhorn(mixes, scale, base, hc, iters, eps):
    pre = sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + eps
    post = 2.0 * sigmoid(mixes[..., hc:2 * hc] * scale[1] + base[hc:2 * hc])
    comb = (mixes[..., 2 * hc:] * scale[2] + base[2 * hc:]).reshape(*mixes.shape[:-1], hc, hc)
    comb = comb - comb.max(-1, keepdims=True)
    comb = np.exp(comb)
    comb = comb / comb.sum(-1, keepdims=True) + eps
    comb = comb / (comb.sum(-2, keepdims=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdims=True) + eps)
        comb = comb / (comb.sum(-2, keepdims=True) + eps)
    return pre.astype(np.float32), post.astype(np.float32), comb.astype(np.float32)


def block_attention_core(q, keys, sink, cos, sin, scale, rd):
    """q [B,H,Dh] (RoPE'd), keys [N,Dh] (shared K==V), sink [H]; returns inverse-RoPE'd [B,H,Dh].
    sparse_attn semantics: sink joins the softmax denominator only."""
    sc = np.einsum("bhd,nd->bhn", q, keys) * scale
    sk = sink[None, :, None]
    m = np.maximum(sc.max(-1, keepdims=True), sk)
    e = np.exp(sc - m)
    den = e.sum(-1, keepdims=True) + np.exp(sk - m)
    o = np.einsum("bhn,nd->bhd", e / den, keys)
    return rope_tail(o, cos, sin, rd, inverse=True)


def markov_chain_ref(base_logits, markov_head, markov_embed, anchor, xh, conf_w, temperature_zero=True):
    """DSparkBlock.forward_head tail: sequential Markov bias + argmax, then the confidence head.
    base_logits [B,V] (main head of the normed hidden), returns (output_ids[B+1], logits[B,V], confidence[B])."""
    B = base_logits.shape[0]
    logits = base_logits.astype(np.float32).copy()
    out = np.empty(B + 1, np.int64)
    out[0] = anchor
    memb = []
    for i in range(B):
        e = markov_embed[out[i]]
        logits[i] += markov_head @ e
        memb.append(e)
        out[i + 1] = int(np.argmax(logits[i]))
    conf = np.concatenate([xh, np.stack(memb)], -1) @ conf_w
    return out, logits, conf.astype(np.float32)


# ------------------------------------------------------------------------------------- drafter
class DSparkDrafter:
    """params: see make_params() in test_dspark_parity.py for the layout (plain dict of float32 arrays)."""

    def __init__(self, cfg: DSparkCfg, params: dict):
        self.c, self.p = cfg, params
        self.cos, self.sin = rope_tables(cfg.rope_dim, params["max_seq"], cfg.rope_theta)
        # one sliding-window ring of *main* KV per DSpark layer
        self.win = [np.zeros((cfg.window, cfg.head_dim), np.float32) for _ in range(cfg.n_mtp)]

    # -- hyper-connection helpers (Block.hc_*) --------------------------------------------------
    def hc_mixes(self, x, fn, scale, base):
        c = self.c
        xf = x.reshape(x.shape[0], -1).astype(np.float32)        # [s, hc*d]
        rs = 1.0 / np.sqrt((xf * xf).mean(-1, keepdims=True) + c.norm_eps)
        return hc_split_sinkhorn((xf @ fn.T) * rs, scale, base, c.hc_mult, c.hc_iters, c.hc_eps)

    @staticmethod
    def hc_pre(x, pre):                     # x [s,hc,d], pre [s,hc] -> [s,d]
        return (pre[..., None] * x).sum(1)

    @staticmethod
    def hc_post(y, residual, post, comb):   # y [s,d], residual [s,hc,d] -> [s,hc,d]
        return post[..., None] * y[:, None, :] + np.einsum("sjk,sjd->skd", comb, residual)

    # -- attention ---------------------------------------------------------------------------------
    def attn(self, li, x, start_pos, main_x):
        """x [B,d] block rows (None during prefill), main_x [S,d] projected main hidden."""
        c, L = self.c, self.p["layers"][li]
        rd, W = c.rope_dim, c.window
        S = main_x.shape[0]
        main_kv = rmsnorm(main_x @ L["wkv"].T, L["kv_norm"], c.norm_eps)
        main_kv = rope_tail(main_kv, self.cos[start_pos:start_pos + S], self.sin[start_pos:start_pos + S], rd)
        if start_pos == 0:                                       # prefill only seeds the ring (slot = pos % W)
            for pos in range(S):
                self.win[li][pos % W] = main_kv[pos]
            return None
        B = x.shape[0]
        assert S == 1, "reference DSparkAttention squeezes dim 1: single main position per draft step"
        qr = rmsnorm(x @ L["wq_a"].T, L["q_norm"], c.norm_eps)
        q = (qr @ L["wq_b"].T).reshape(B, c.n_heads, c.head_dim)
        cs, sn = self.cos[start_pos + S:start_pos + S + B], self.sin[start_pos + S:start_pos + S + B]
        q = rope_tail(q, cs, sn, rd)
        kv = rmsnorm(x @ L["wkv"].T, L["kv_norm"], c.norm_eps)
        kv = rope_tail(kv, cs, sn, rd)
        self.win[li][start_pos % W] = main_kv[0]
        n_win = min(W, start_pos + 1)                            # get_dspark_topk_idxs: arange(min(W, sp+1)) ...
        keys = np.concatenate([self.win[li][:n_win], kv], 0)     # ... + W + arange(B): block attends fully to itself
        o = block_attention_core(q, keys, L["attn_sink"], cs, sn, c.head_dim ** -0.5, rd)
        o = o.reshape(B, c.o_groups, -1)
        wo_a = L["wo_a"].reshape(c.o_groups, c.o_lora, -1)
        o = np.einsum("bgd,grd->bgr", o, wo_a).reshape(B, -1)
        return o @ L["wo_b"].T

    # -- MoE --------------------------------------------------------------------------------------
    def moe(self, li, x):
        c, L = self.c, self.p["layers"][li]
        sc = softplus(x @ L["gate_w"].T / c.gate_temp) ** 0.5
        idx = np.argsort(-(sc + L["gate_b"]), axis=-1, kind="stable")[:, :c.top_k]
        w = np.take_along_axis(sc, idx, 1)
        w = w / (w.sum(-1, keepdims=True) + 1e-20) * c.route_scale

        def ffn(xx, w1, w2, w3):                      # SwiGLU hidden: up clamped both sides, gate only from above
            g, u = xx @ w1.T, xx @ w3.T
            u = np.clip(u, -c.swiglu_limit, c.swiglu_limit)
            g = np.minimum(g, c.swiglu_limit)
            return g * sigmoid(g) * u

        y = np.zeros_like(x)
        for t in range(x.shape[0]):
            for j in range(c.top_k):
                w1, w2, w3 = L["experts"][idx[t, j]]
                y[t] += (w[t, j] * ffn(x[t], w1, w2, w3)) @ w2.T
        w1, w2, w3 = L["shared"]
        h = ffn(x, w1, w2, w3)
        return y + h @ w2.T, idx

    # -- one block ----------------------------------------------------------------------------------
    def block(self, li, x, start_pos, pre_mix, main_x):
        c, L = self.c, self.p["layers"][li]
        if start_pos == 0:
            self.attn(li, None, 0, main_x)
            return x, pre_mix, None
        res = x
        a_pre, a_post, a_comb = self.hc_mixes(x, L["hc_attn_fn"], L["hc_attn_scale"], L["hc_attn_base"])
        h = rmsnorm(self.hc_pre(x, pre_mix), L["attn_norm"], c.norm_eps)
        x = self.hc_post(self.attn(li, h, start_pos, main_x), res, a_post, a_comb)
        res = x
        f_pre, f_post, f_comb = self.hc_mixes(x, L["hc_ffn_fn"], L["hc_ffn_scale"], L["hc_ffn_base"])
        h = rmsnorm(self.hc_pre(x, a_pre), L["ffn_norm"], c.norm_eps)
        y, idx = self.moe(li, h)
        return self.hc_post(y, res, f_post, f_comb), f_pre, idx

    # -- forward_spec -------------------------------------------------------------------------------
    def forward_spec(self, last_id, main_hidden, start_pos, temperature_zero=True):
        """last_id: int (the token the main model just emitted); main_hidden [S, n_target*dim].
        Returns None for start_pos==0 else dict(output_ids[B+1], logits[B,V], confidence[B], routed[3][B,k])."""
        c, P = self.c, self.p
        main_x = rmsnorm(main_hidden @ P["main_proj"].T, P["main_norm"], c.norm_eps)
        ids = np.full(c.block_size, c.noise_id, np.int64)
        ids[0] = last_id
        x = np.repeat(P["embed"][ids][:, None, :], c.hc_mult, 1)
        pre_mix = np.zeros((c.block_size, c.hc_mult), np.float32)
        pre_mix[:, 0] = 1.0
        routed = []
        for li in range(c.n_mtp):
            x, pre_mix, idx = self.block(li, x, start_pos, pre_mix, main_x)
            routed.append(idx)
        if start_pos == 0:
            return None
        xh = self.hc_pre(x, pre_mix)
        logits = (rmsnorm(xh, P["norm"], c.norm_eps) @ P["head"].T).astype(np.float32)
        out, logits, conf = markov_chain_ref(logits, P["markov_head"], P["markov_embed"], last_id, xh, P["conf_w"])
        return dict(output_ids=out, logits=logits, confidence=conf, routed=routed, hidden=xh)


# --------------------------------------------------------------------- confidence truncation (M)
def truncate_by_confidence(conf, p_min=0.65, min_keep=1, mode="token"):
    """conf[i] = raw confidence logit of draft token i+1 (reference DSparkConfidenceHead output).
    ASSUMPTION (reference repo defines no consumer): p_i = sigmoid(conf_i) = P(draft i accepted | prefix ok).
    mode 'token': stop at the first i with p_i < p_min.   mode 'cum': stop when prod_{j<=i} p_j < p_min.
    Returns n_keep in [min_keep, B]; verifier width M = 1 + n_keep in [2, B+1]."""
    p = sigmoid(np.asarray(conf, np.float64))
    keep = len(p)
    run = 1.0
    for i, pi in enumerate(p):
        run *= pi
        if (pi < p_min) if mode == "token" else (run < p_min):
            keep = i
            break
    return int(min(max(keep, min_keep), len(p)))


# ------------------------------------------------------------------------------------ acceptance
def accept_greedy(draft, target_argmax):
    """draft[n]: drafted ids d1..dn.  target_argmax[n+1]: verifier argmax at verify input [t0, d1..dn]
    (index i predicts the token that follows input i).  Returns (emitted tokens, n_accepted).
    Always emits n_acc+1 tokens (accepted prefix + 1 correction/bonus token)."""
    n = len(draft)
    k = 0
    while k < n and draft[k] == target_argmax[k]:
        k += 1
    return list(draft[:k]) + [int(target_argmax[k])], k


def accept_sampled(draft, q_probs, p_probs, rng):
    """Standard speculative sampling (Leviathan/Chen).  q_probs[n,V] draft dist used to sample draft[i];
    p_probs[n+1,V] target dist at the same positions.  Output is distributed exactly as p."""
    out = []
    for i, d in enumerate(draft):
        if rng.random() < min(1.0, p_probs[i, d] / max(q_probs[i, d], 1e-30)):
            out.append(int(d))
            continue
        r = np.maximum(p_probs[i] - q_probs[i], 0.0)
        out.append(int(rng.choice(len(r), p=r / r.sum())))
        return out, i
    out.append(int(rng.choice(p_probs.shape[1], p=p_probs[len(draft)])))
    return out, len(draft)


# ----------------------------------------------------------------- sharded tropical argmax (TP=3)
def split_rows(n, parts):
    """remainder to the lowest ranks (matches genesis-v2 FastTp3 split_rows): 129280 -> 43094/43093/43093."""
    base, rem = divmod(n, parts)
    sizes = [base + (1 if r < rem else 0) for r in range(parts)]
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    return list(map(int, starts)), sizes


def ordered_key(v):
    """float32 -> uint32 whose unsigned order equals float order (-0.0 < +0.0 is merged to +0.0; NaN -> lowest)."""
    v = np.asarray(v, np.float32)
    v = np.where(np.isnan(v), np.float32(-np.inf), v)
    v = np.where(v == 0, np.float32(0.0), v)
    u = v.view(np.uint32)
    return np.where(u & 0x80000000, ~u, u | 0x80000000).astype(np.uint32)


def pack_tropical(val, gid):
    """u64 = key(val)<<32 | (0xFFFFFFFF - id): numeric max == (max value, lowest id on ties).  8 bytes/token."""
    return (ordered_key(val).astype(np.uint64) << np.uint64(32)) | (np.uint64(0xFFFFFFFF) - np.asarray(gid, np.uint64))


def unpack_id(p):
    return (np.uint64(0xFFFFFFFF) - (np.asarray(p, np.uint64) & np.uint64(0xFFFFFFFF))).astype(np.int64)


def tropical_argmax_sharded(logits_full, parts=3):
    """logits_full [M,V]. Each shard computes its local (max, id) and ships ONE u64 per token; merge = max."""
    starts, sizes = split_rows(logits_full.shape[1], parts)
    packed = []
    for s, n in zip(starts, sizes):
        sh = logits_full[:, s:s + n]
        # ties -> lowest index inside the shard (np.argmax is first-occurrence)
        li = np.argmax(np.where(np.isnan(sh), -np.inf, sh), axis=1)
        packed.append(pack_tropical(sh[np.arange(sh.shape[0]), li], li + s))
    merged = np.maximum.reduce(packed)
    return unpack_id(merged), merged
