#!/usr/bin/env python3
"""CPU parity for the DSpark drafter / acceptance / truncation / sharded tropical argmax.

Run with the torch-CPU venv (no GPU is touched):
    $HOME/venvs/hfconvert/bin/python $WORK/test_dspark_parity.py

What is compared
  A. REAL $MNT/e/.../inference/model.py (DSparkBlock/DSparkAttention/Gate/MoE/Block/ParallelHead/Transformer.forward_spec,
     loaded read-only, no bytecode written) vs dspark_ref.py (independent numpy), on a tiny synthetic fixture,
     over a prefill that wraps the sliding-window ring and 4 decode steps.
     The tilelang kernels that cannot be imported here (sparse_attn, hc_split_sinkhorn) are replaced by torch
     transcriptions of inference/kernel.py; act_quant is the identity; weights are fp32 (quantisation noise is out of scope).
  B. speculative loop losslessness (greedy output == plain greedy), with and without confidence truncation.
  C. confidence truncation semantics, M range 2..6.
  D. sampled acceptance reproduces the target distribution (Monte Carlo total-variation).
  E. 3-way vocab-sharded tropical argmax == np.argmax (ties, NaN, -0.0, shard boundaries, real 129280 split).
  F. (if built) the REAL .hip kernel sources, executed on CPU through hip_emu, vs the numpy reference.
"""
import importlib.util
import os
import subprocess
import sys
import types

sys.dont_write_bytecode = True            # never write __pycache__ into the read-only reference tree
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import torch
import torch.nn.functional as F

import dspark_ref as R

REF_DIR = "$MNT/e/models-test/deepseek-v4.1-flash-1214/inference"
FAILS = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (("  " + info) if info else ""))
    if not ok:
        FAILS.append(name)


# ------------------------------------------------------------------------------ stubs for model.py
def install_stubs():
    k = types.ModuleType("kernel")
    k.act_quant = lambda x, *a, **kw: x if (a[3:4] == (True,) or kw.get("inplace")) else (x, None)
    k.fp4_act_quant = lambda *a, **kw: None
    k.fp4_gemm = k.fp8_gemm = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("quantised gemm not in fixture"))

    def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
        # transcription of sparse_attn_kernel: gather by idx (-1 = empty), softmax with sink in the denominator only
        b, m, h, d = q.shape
        o = torch.zeros_like(q)
        for bi in range(b):
            for mi in range(m):
                idx = topk_idxs[bi, mi].long()
                idx = idx[idx >= 0]
                kk = kv[bi, idx]                                    # [n, d]
                s = torch.einsum("hd,nd->hn", q[bi, mi], kk) * softmax_scale
                mx = torch.cat([s, attn_sink[:, None]], 1).max(1, keepdim=True)[0]
                e = torch.exp(s - mx)
                den = e.sum(1, keepdim=True) + torch.exp(attn_sink[:, None] - mx)
                o[bi, mi] = (e / den) @ kk
        return o

    k.sparse_attn = sparse_attn

    def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
        hc = hc_mult
        pre = torch.sigmoid(mixes[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
        post = 2 * torch.sigmoid(mixes[..., hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])
        comb = (mixes[..., 2 * hc:] * hc_scale[2] + hc_base[2 * hc:]).unflatten(-1, (hc, hc))
        comb = comb.softmax(-1) + eps
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
        for _ in range(sinkhorn_iters - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + eps)
            comb = comb / (comb.sum(-2, keepdim=True) + eps)
        return pre, post, comb

    k.hc_split_sinkhorn = hc_split_sinkhorn
    sys.modules["kernel"] = k

    e = types.ModuleType("engram")

    class EngramLayout:
        @staticmethod
        def from_args(a):
            return None

    e.EngramLayout, e.NgramHashState = EngramLayout, object
    sys.modules["engram"] = e
    ip = types.ModuleType("image_processor")
    ip.IMAGE = ip.IMAGE_END = ip.IMAGE_NEW_LINE = ip.IMAGE_START = 0
    sys.modules["image_processor"] = ip
    v = types.ModuleType("vision")
    v.ViT = v.Aligner = object
    sys.modules["vision"] = v


def load_model_py():
    install_stubs()
    spec = importlib.util.spec_from_file_location("ds41_model_ref", os.path.join(REF_DIR, "model.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------------------------- fixture
TINY = dict(dim=64, vocab=96, n_heads=4, head_dim=32, rope_dim=16, q_lora=32, o_groups=2, o_lora=16, window=8,
            hc_mult=4, hc_iters=20, moe_inter=48, n_experts=8, top_k=3, n_layers_main=4, n_mtp=3, block_size=5,
            markov_rank=16, noise_id=95, target_layers=(1, 2, 3))


def build_reference(M, cfg: R.DSparkCfg, seed=0):
    torch.manual_seed(seed)
    M.world_size, M.rank = 1, 0
    M.default_dtype = torch.float32
    args = M.ModelArgs(
        max_batch_size=1, max_seq_len=64, temperature=0.0, dtype="bf16", expert_dtype=None, vocab_size=cfg.vocab,
        dim=cfg.dim, moe_inter_dim=cfg.moe_inter, n_layers=cfg.n_layers_main, n_mtp_layers=cfg.n_mtp,
        n_heads=cfg.n_heads, n_routed_experts=4, n_shared_experts=1, n_activated_experts=2, route_scale=cfg.route_scale,
        swiglu_limit=cfg.swiglu_limit, q_lora_rank=cfg.q_lora, head_dim=cfg.head_dim, rope_head_dim=cfg.rope_dim,
        norm_eps=cfg.norm_eps, o_groups=cfg.o_groups, o_lora_rank=cfg.o_lora, window_size=cfg.window,
        compress_ratios=(0,) * (cfg.n_layers_main + cfg.n_mtp), kv_source_layers=(), index_source_layers=(),
        candidate_source_layer=-1, rope_theta=cfg.rope_theta, hc_mult=cfg.hc_mult, hc_sinkhorn_iters=cfg.hc_iters,
        hc_eps=cfg.hc_eps, dspark_block_size=cfg.block_size, dspark_noise_token_id=cfg.noise_id,
        dspark_target_layer_ids=cfg.target_layers, dspark_markov_rank=cfg.markov_rank,
        dspark_n_routed_experts=cfg.n_experts, dspark_n_activated_experts=cfg.top_k)
    model = M.Transformer(args)
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 0:
                continue
            if p.dtype != torch.float32:
                p.data = p.data.float()
            if name.endswith("norm.weight"):
                p.copy_(1 + 0.1 * torch.randn(p.shape, generator=g))
            elif "hc_" in name and name.endswith("_fn"):
                p.copy_(0.05 * torch.randn(p.shape, generator=g))
            elif name.endswith("_base"):
                p.copy_(0.2 * torch.randn(p.shape, generator=g))
            elif name.endswith("_scale") and "hc_" in name:
                p.copy_(0.5 + 0.2 * torch.rand(p.shape, generator=g))
            elif name.endswith("gate.bias") or name.endswith("gate.bias_vl"):
                p.copy_(0.05 * torch.randn(p.shape, generator=g))
            elif name.endswith("attn_sink"):
                p.copy_(0.5 * torch.randn(p.shape, generator=g))
            elif "embed" in name:
                p.copy_(torch.randn(p.shape, generator=g))
            else:
                fan_in = p.shape[-1] if p.ndim > 1 else 1
                p.copy_(torch.randn(p.shape, generator=g) / fan_in ** 0.5)
    return model, args


def extract_params(model, cfg: R.DSparkCfg, max_seq=64):
    t = lambda x: x.detach().float().numpy().copy()
    P = dict(max_seq=max_seq, embed=t(model.embed.weight), head=t(model.head.weight), layers=[])
    for i, m in enumerate(model.mtp):
        a = m.attn
        P["layers"].append(dict(
            wq_a=t(a.wq_a.weight), q_norm=t(a.q_norm.weight), wq_b=t(a.wq_b.weight), wkv=t(a.wkv.weight),
            kv_norm=t(a.kv_norm.weight), wo_a=t(a.wo_a.weight), wo_b=t(a.wo_b.weight), attn_sink=t(a.attn_sink),
            attn_norm=t(m.attn_norm.weight), ffn_norm=t(m.ffn_norm.weight),
            hc_attn_fn=t(m.hc_attn_fn), hc_attn_base=t(m.hc_attn_base), hc_attn_scale=t(m.hc_attn_scale),
            hc_ffn_fn=t(m.hc_ffn_fn), hc_ffn_base=t(m.hc_ffn_base), hc_ffn_scale=t(m.hc_ffn_scale),
            gate_w=t(m.ffn.gate.weight), gate_b=t(m.ffn.gate.bias),
            experts=[(t(e.w1.weight), t(e.w2.weight), t(e.w3.weight)) for e in m.ffn.experts],
            shared=(t(m.ffn.shared_experts.w1.weight), t(m.ffn.shared_experts.w2.weight),
                    t(m.ffn.shared_experts.w3.weight))))
    P["main_proj"], P["main_norm"] = t(model.mtp[0].main_proj.weight), t(model.mtp[0].main_norm.weight)
    last = model.mtp[-1]
    P["norm"] = t(last.norm.weight)
    P["markov_embed"], P["markov_head"] = t(last.markov_head.embed.weight), t(last.markov_head.head.weight)
    P["conf_w"] = t(last.confidence_head.proj.weight)[0]
    return P


# ---------------------------------------------------------------------------------------------- A
def test_forward_parity():
    M = load_model_py()
    cfg = R.DSparkCfg(**TINY)
    model, args = build_reference(M, cfg)
    P = extract_params(model, cfg)
    drafter = R.DSparkDrafter(cfg, P)
    captured = []
    for m in model.mtp:
        m.ffn.gate.register_forward_hook(lambda mod, i, o: captured.append(o[1].clone()))

    rng = np.random.default_rng(7)
    S = 12                                                   # > window(8): exercises the ring wrap of the prefill
    nt = len(cfg.target_layers)
    mh = rng.standard_normal((1, S, nt * cfg.dim)).astype(np.float32)
    last = 17
    with torch.inference_mode():
        r0 = model.forward_spec(torch.tensor([last]), torch.from_numpy(mh), 0)
    n0 = drafter.forward_spec(last, mh[0], 0)
    check("A0 prefill returns None (both)", r0 is None and n0 is None)

    ok_ids = ok_logit = ok_conf = ok_route = True
    worst = dict(logit=0.0, conf=0.0)
    for step in range(4):
        sp = S + step
        mh1 = rng.standard_normal((1, 1, nt * cfg.dim)).astype(np.float32)
        last = int(rng.integers(0, cfg.vocab - 1))
        captured.clear()
        with torch.inference_mode():
            ids, logits, conf = model.forward_spec(torch.tensor([last]), torch.from_numpy(mh1), sp)
        out = drafter.forward_spec(last, mh1[0], sp)
        ok_ids &= ids[0].tolist() == out["output_ids"].tolist()
        dl = np.abs(logits[0].numpy() - out["logits"]).max()
        dc = np.abs(conf[0].numpy() - out["confidence"]).max()
        worst["logit"], worst["conf"] = max(worst["logit"], dl), max(worst["conf"], dc)
        ok_logit &= dl < 2e-3
        ok_conf &= dc < 2e-3
        ok_route &= all(np.array_equal(np.sort(captured[l].numpy(), 1), np.sort(out["routed"][l], 1)) for l in range(3))
    check("A1 draft token ids (block_size+1 incl. anchor) identical", ok_ids)
    check("A2 logits incl. Markov bias match", ok_logit, f"max|d|={worst['logit']:.2e}")
    check("A3 confidence head matches", ok_conf, f"max|d|={worst['conf']:.2e}")
    check("A4 per-layer routed expert ids identical (3 layers x 5 tokens, top-3)", ok_route)
    return cfg, P, M, model


# ---------------------------------------------------------------------------------------------- B/C
def toy_target(table):
    """deterministic 'main model': next token depends on the previous one only."""
    return lambda prev: int(np.argmax(table[prev]))


def spec_decode(cfg, P, target_next, first, n_new, p_min=None, S=10, seed=3):
    """Greedy speculative loop: DSpark drafts (numpy ref), toy target verifies, accept_greedy."""
    rng = np.random.default_rng(seed)
    drafter = R.DSparkDrafter(cfg, P)
    drafter.forward_spec(first, rng.standard_normal((S, len(cfg.target_layers) * cfg.dim)).astype(np.float32), 0)
    seq, steps, widths = [first], 0, []
    pos = S
    while len(seq) < n_new:
        mh = rng.standard_normal((1, len(cfg.target_layers) * cfg.dim)).astype(np.float32)
        d = drafter.forward_spec(seq[-1], mh, pos)
        draft = list(d["output_ids"][1:])
        n_keep = len(draft) if p_min is None else R.truncate_by_confidence(d["confidence"], p_min)
        draft = draft[:n_keep]
        widths.append(1 + n_keep)
        tgt, cur = [], seq[-1]
        for x in [seq[-1]] + draft:                          # verifier: argmax at each of the M input positions
            tgt.append(target_next(x))
        emitted, k = R.accept_greedy(draft, tgt)
        seq += emitted
        pos += len(emitted)
        steps += 1
    return seq[:n_new], steps, widths


def test_spec_loop(cfg, P):
    rng = np.random.default_rng(11)
    table = rng.standard_normal((cfg.vocab, cfg.vocab))
    tn = toy_target(table)
    plain = [5]
    for _ in range(39):
        plain.append(tn(plain[-1]))
    full, steps_full, w_full = spec_decode(cfg, P, tn, 5, 40)
    check("B1 greedy speculative output == plain greedy (lossless)", full == plain, f"{steps_full} verify steps for 40 tokens")
    trunc, steps_tr, w_tr = spec_decode(cfg, P, tn, 5, 40, p_min=0.65)
    check("B2 confidence truncation stays lossless", trunc == plain, f"verify widths M={sorted(set(w_tr))}")
    check("B3 verifier width M in [2, block_size+1] (full: M==6)", all(2 <= w <= 6 for w in w_tr) and set(w_full) == {6})
    # acceptance logic unit cases
    check("B4 accept_greedy all accepted -> bonus token", R.accept_greedy([1, 2, 3], [1, 2, 3, 9]) == ([1, 2, 3, 9], 3))
    check("B5 accept_greedy first mismatch -> correction token", R.accept_greedy([1, 2, 3], [1, 7, 3, 9]) == ([1, 7], 1))
    check("B6 accept_greedy zero accepted still emits 1 token", R.accept_greedy([4, 2], [8, 2, 1]) == ([8], 0))


def test_spec_loop_noisy_oracle():
    """Drafts that are right with a position-dependent probability (confidence head = noisy logit of that probability)."""
    rng = np.random.default_rng(21)
    V, B = 50, 5
    table = rng.standard_normal((V, V))
    tn = toy_target(table)
    plain = [3]
    for _ in range(599):
        plain.append(tn(plain[-1]))
    acc_p = np.array([0.92, 0.85, 0.75, 0.6, 0.45])          # per-position conditional acceptance probability

    def run(p_min):
        r = np.random.default_rng(99)
        seq, steps, widths, accepted = [3], 0, [], 0
        while len(seq) < 600:
            true, cur = [], seq[-1]
            for _ in range(B):
                cur = tn(cur)
                true.append(cur)
            draft, alive = [], True
            for i in range(B):
                alive = alive and (r.random() < acc_p[i])
                draft.append(true[i] if alive else int((true[i] + 1 + r.integers(0, V - 1)) % V))
            conf = np.log(acc_p / (1 - acc_p)) + 0.5 * r.standard_normal(B)
            keep = B if p_min is None else R.truncate_by_confidence(conf, p_min)
            draft = draft[:keep]
            tgt = [tn(x) for x in [seq[-1]] + draft]
            em, k = R.accept_greedy(draft, tgt)
            seq += em
            steps += 1
            widths.append(1 + keep)
            accepted += len(em)
        return seq[:600], steps, np.mean(widths), 600 / steps
    s0, st0, w0, tau0 = run(None)
    s1, st1, w1, tau1 = run(0.65)
    check("B7 noisy-oracle drafts: lossless with and without truncation", s0 == plain and s1 == plain)
    check("B8 truncation narrows the verifier (mean M smaller) at modest tau cost", w1 < w0 and tau1 > 1.5,
          f"full: M={w0:.2f} tau={tau0:.2f} | p_min=.65: M={w1:.2f} tau={tau1:.2f}")


def test_truncation():
    lg = lambda p: float(np.log(p / (1 - p)))
    c = [lg(.9), lg(.8), lg(.5), lg(.95), lg(.99)]
    check("C1 token mode stops at first p<0.65", R.truncate_by_confidence(c, 0.65) == 2)
    check("C2 min_keep floor -> M>=2", R.truncate_by_confidence([lg(.1)] * 5, 0.65) == 1)
    check("C3 all confident -> keep 5 (M=6)", R.truncate_by_confidence([lg(.99)] * 5, 0.65) == 5)
    check("C4 cumulative mode more aggressive", R.truncate_by_confidence([lg(.8)] * 5, 0.65, mode="cum") == 1
          and R.truncate_by_confidence([lg(.8)] * 5, 0.65, mode="token") == 5)
    rng = np.random.default_rng(0)
    ok = True
    for _ in range(500):
        cc = rng.standard_normal(5) * 2
        k = R.truncate_by_confidence(cc, 0.65)
        p = 1 / (1 + np.exp(-cc))
        brute = next((i for i in range(5) if p[i] < 0.65), 5)
        ok &= k == min(max(brute, 1), 5)
    check("C5 matches brute-force definition on 500 random vectors", ok)


# ---------------------------------------------------------------------------------------------- D
def test_sampled_acceptance():
    rng = np.random.default_rng(1)
    V, n = 6, 3
    q = rng.dirichlet(np.ones(V), size=n)
    p = rng.dirichlet(np.ones(V), size=n + 1)
    N = 60000
    first = np.zeros(V)
    for _ in range(N):
        draft = [int(rng.choice(V, p=q[i])) for i in range(n)]    # q_i independent of prefix here: marginal test of pos 0
        out, _ = R.accept_sampled(draft, q, p, rng)
        first[out[0]] += 1
    tv = 0.5 * np.abs(first / N - p[0]).sum()
    check("D1 sampled acceptance: first emitted token ~ target p (TV<0.01)", tv < 0.01, f"TV={tv:.4f}")


# ---------------------------------------------------------------------------------------------- E
def test_tropical():
    rng = np.random.default_rng(5)
    st, sz = R.split_rows(129280, 3)
    check("E1 real vocab split 129280 -> 43094/43093/43093", sz == [43094, 43093, 43093] and st == [0, 43094, 86187])
    x = rng.standard_normal((6, 129280)).astype(np.float32)
    ids, packed = R.tropical_argmax_sharded(x)
    check("E2 sharded == np.argmax (M=6, V=129280)", np.array_equal(ids, x.argmax(1)))
    check("E3 wire payload = 8 B/token", packed.dtype == np.uint64 and packed.itemsize == 8)
    y = rng.standard_normal((6, 129280)).astype(np.float32)
    for r, g in enumerate([0, 43093, 43094, 86186, 86187, 129279]):   # winner on every shard boundary
        y[r, g] = 50.0
    ids, _ = R.tropical_argmax_sharded(y)
    check("E4 winners placed on shard boundaries", np.array_equal(ids, [0, 43093, 43094, 86186, 86187, 129279]))
    t = np.zeros((4, 129280), np.float32)
    t[0, [10, 50000, 100000]] = 3.0                                   # tie across all 3 shards -> lowest id
    t[1, [43093, 43094]] = 3.0                                         # tie across a boundary
    t[2, :] = -0.0
    t[2, 7] = 0.0                                                      # +0 vs -0: equal -> lowest id (0)
    t[3, :] = np.nan
    t[3, 99999] = -1e30
    ids, _ = R.tropical_argmax_sharded(t)
    check("E5 ties resolve to lowest global id; -0.0==+0.0; NaN ordered below everything",
          list(ids) == [10, 43093, 0, 99999], str(list(ids)))
    nz = (-1e9 * np.abs(rng.standard_normal((3, 129280)))).astype(np.float32)
    ids, _ = R.tropical_argmax_sharded(nz)
    check("E6 all-negative logits (sign-flip key path)", np.array_equal(ids, nz.argmax(1)))
    full_bytes = 129280 * 4
    check("E7 BAR0 bytes: fp32 logits / 8 B payload", full_bytes // 8 == 64640, f"{full_bytes} B -> 8 B = {full_bytes/8:.0f}x")


# ---------------------------------------------------------------------------------------------- F
def test_emulated_kernels():
    exe = os.path.join(HERE, "build", "emu_kernels_test")
    if not os.path.exists(exe):
        print("SKIP F  (build/emu_kernels_test missing; run ./build.sh emu)")
        return
    r = subprocess.run([exe], capture_output=True, text=True, timeout=600)
    sys.stdout.write(r.stdout)
    check("F  hip_emu kernel parity binary exit 0", r.returncode == 0, r.stderr.strip()[-200:])


if __name__ == "__main__":
    cfg, P, M, model = test_forward_parity()
    test_spec_loop(cfg, P)
    test_spec_loop_noisy_oracle()
    test_truncation()
    test_sampled_acceptance()
    test_tropical()
    test_emulated_kernels()
    print("\n%s" % ("ALL PASS" if not FAILS else "FAILED: " + ", ".join(FAILS)))
    sys.exit(1 if FAILS else 0)
