#!/usr/bin/env python3
"""Pure-CPU audit of blk.40 (MTP) on real NemoChonk-95B weights against par40/ref trunk hidden states."""
import json
import os
import sys
import numpy as np

sys.path.insert(0, "/srv/dev-bulk/builds/m5n/neonmtp/src/tools/m5n")
import m5n_oracle as mo
from m5n_gguf import GgufCheckpoint
from m5n_tok import Tekken

GGUF_PATH = "/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf"
REF_DIR = "/srv/dev-bulk/builds/m5n/wins/work/par40/ref"
GPU_DIR = "/srv/dev-bulk/builds/m5n/wins/work/real40_v26"
TOK_PATH = "/srv/dev-bulk/builds/m5n/mtp-prefill/work/tekken.json"

F32 = np.float32

def softmax(x):
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=-1, keepdims=True)

def main():
    tok = Tekken(TOK_PATH)
    ck = GgufCheckpoint(GGUF_PATH)
    with open(os.path.join(REF_DIR, "run.json")) as f:
        run = json.load(f)
    prompt = run["prompt_tokens"]  # len 22
    gen = run["generated"]         # len 4: [34, 1073, 2731, 14852]
    # final.npy has 25 rows: prompt[0..21] (rows 0..21), then gen[0], gen[1], gen[2] (rows 22..24)
    tokens = prompt + gen[:-1]     # len 25
    assert len(tokens) == 25

    h_ref = np.load(os.path.join(REF_DIR, "final.npy")).astype(F32)
    h_gpu = np.load(os.path.join(GPU_DIR, "final.npy")).astype(F32)
    s39 = np.load(os.path.join(REF_DIR, "b39.streams.npy")).astype(F32).reshape(25, 3, 3072)

    # Check pre-output_norm readout vs final.npy
    hc_read = ck.g.read("hc_head_read.weight")
    out_norm = ck.g.read("output_norm.weight")
    h_prenorm = np.einsum("s,tsd->td", hc_read, s39).astype(F32)
    h_rebuilt = mo.rms(h_prenorm, out_norm, 1e-5)
    cos_rebuild = float(np.min(np.sum(h_rebuilt * h_ref, axis=1) / (np.linalg.norm(h_rebuilt, axis=1) * np.linalg.norm(h_ref, axis=1))))
    cos_gpu = float(np.min(np.sum(h_gpu * h_ref, axis=1) / (np.linalg.norm(h_gpu, axis=1) * np.linalg.norm(h_ref, axis=1))))
    print(f"Rebuild final from b39.streams min_cos={cos_rebuild:.6f}; GPU vs CPU ref final min_cos={cos_gpu:.6f}")

    # Load output.weight once (Q8_0 -> f32 in chunks to compute logits)
    print("Computing exact trunk logits for all 25 positions...", flush=True)
    # Use a helper that multiplies [N, 3072] @ output.weight.T in chunks of 16384 rows to save RAM
    def compute_logits(H):
        H = np.asarray(H, F32)
        N = H.shape[0]
        out = np.empty((N, 262144), F32)
        for a in range(0, 262144, 16384):
            w = ck.g.read("output.weight", a, 16384)
            out[:, a:a+16384] = H @ w.T
        return out

    # Actually let's cache output.weight in FP16 (1.6 GB) or keep chunking? Let's check speed: 16 chunks of 16384 rows.
    # Let's cache output.weight in memory as F32? 262144*3072*4 = 3.2 GB! Machine has plenty of RAM; let's check or use F16/F32.
    # Better: pass all hidden states to compute_logits in ONE batch at the end!
    L_trunk = compute_logits(h_ref)
    trunk_top1 = L_trunk.argmax(axis=1)
    trunk_probs = softmax(L_trunk)
    print("Verify generated tokens:", list(trunk_top1[21:25]), "vs run.json:", gen)
    assert list(trunk_top1[21:25]) == gen

    # Load blk.40 model helper
    m = mo.Model(ck, cache_gb=4.0, taps=False)

    # Custom mtp_step supporting ablations
    def run_mtp_variant(name, H_src, *, int8_act=False, shift=False, swap_eh=False,
                        shortcut_post_attn=False, pass_prenorm_next=False, fp32_kv=True,
                        no_enorm_hnorm=False):
        m.int8_act = int8_act
        st = {}
        pre = "mtp_layers.0."
        eps = m.eps

        def one_step(tok_id, h_prev, st_dict):
            e_raw = ck.rows("tok_embeddings.weight", [tok_id])
            h_raw = h_prev[None, :]
            if no_enorm_hnorm:
                e, h = e_raw, h_raw
            else:
                e = mo.rms(e_raw, m.w("mtp_norm_e.weight"), eps)
                h = mo.rms(h_raw, m.w("mtp_norm_h.weight"), eps)
            eh = np.concatenate([h, e], axis=1) if swap_eh else np.concatenate([e, h], axis=1)
            x = (mo.q8_gemv(eh) if int8_act else eh) @ m.w("mtp_linear.weight").T
            cur = mo.rms(x, m.w(pre + "attention_norm.weight"), eps)
            # MQA: optionally override int8 KV
            saved_int8 = m.int8_act
            if fp32_kv:
                m.int8_act = False
            attn_out = m.mqa(pre, cur, st_dict, m.p["mtp"]["dsa"], pre + "attention.", lambda *a: None)
            m.int8_act = saved_int8
            r = x + attn_out
            cur2 = mo.rms(r, m.w(pre + "ffn_norm.weight"), eps)
            short_in = r if shortcut_post_attn else x
            short = mo.rms(short_in, m.w(pre + "shortcut_moe_pre_norm.weight"), eps)
            r2 = r + m.moe_ffn(pre, cur2, short, lambda *a: None)
            out = mo.rms(r2, m.w("mtp_norm.weight"), eps)
            return out[0], r2[0]

        # 1) Teacher-forced depth-1 across positions t = 1..24:
        #    At position t, feed (tokens[t], H_src[t-1]) -> predicts trunk_top1[t]!
        #    If not shift: first feed (tokens[0], zeros) into KV slot 0.
        h_d1 = []
        t_indices = []
        if not shift:
            one_step(tokens[0], np.zeros(3072, F32), st)
        for t in range(1, 25):
            out_t, r_t = one_step(tokens[t], H_src[t - 1], st)
            h_d1.append(out_t)
            t_indices.append(t)

        # 2) Autoregressive depth-1, 2, 3 starting at prompt end (t=21 -> pending=gen[0]=34, H_prev=H_src[21]):
        #    Rebuild KV up to prompt end (tokens[0..21], H_src[0..20])
        st_ar = {}
        if not shift:
            one_step(tokens[0], np.zeros(3072, F32), st_ar)
        for t in range(1, 22):
            one_step(tokens[t], H_src[t - 1], st_ar)
        # Now run 3 chained steps from pending = gen[0]=34 (predicting gen[1]=1073, gen[2]=2731, gen[3]=14852)
        h_ar = []
        cur_tok = gen[0]
        cur_h = H_src[21]
        for d in range(3):
            out_d, r_d = one_step(cur_tok, cur_h, st_ar)
            h_ar.append(out_d)
            # We need argmax to continue chaining — wait: for exactness, feed the TRUE gen[d+1] or greedy?
            # Let's store both: chain with TRUE tokens gen[0], gen[1], gen[2] (since we want to test hidden propagation!)
            cur_tok = gen[d + 1] if d + 1 < len(gen) else gen[-1]
            cur_h = r_d if pass_prenorm_next else out_d

        return name, np.stack(h_d1, axis=0), np.stack(h_ar, axis=0)

    variants = [
        ("V0_engine_int8_shift0", h_ref, dict(int8_act=True,  shift=False, fp32_kv=False)),
        ("V1_fp32_shift0",        h_ref, dict(int8_act=False, shift=False, fp32_kv=True)),
        ("V2_fp32_shift1",        h_ref, dict(int8_act=False, shift=True,  fp32_kv=True)),
        ("V3_fp32_int8kv_shift0", h_ref, dict(int8_act=False, shift=False, fp32_kv=False)),
        ("V4_gpu_h_engine_int8",  h_gpu, dict(int8_act=True,  shift=False, fp32_kv=False)),
        ("V5_prenorm_trunk",      h_prenorm, dict(int8_act=False, shift=False, fp32_kv=True)),
        ("V6_prenorm_next_ar",    h_ref, dict(int8_act=False, shift=False, fp32_kv=True, pass_prenorm_next=True)),
        ("V7_swap_eh",            h_ref, dict(int8_act=False, shift=False, fp32_kv=True, swap_eh=True)),
        ("V8_shortcut_post_attn", h_ref, dict(int8_act=False, shift=False, fp32_kv=True, shortcut_post_attn=True)),
        ("V9_no_enorm_hnorm",     h_ref, dict(int8_act=False, shift=False, fp32_kv=True, no_enorm_hnorm=True)),
    ]

    results = []
    all_H = []
    for name, H_src, kw in variants:
        print(f"Running {name}...", flush=True)
        nm, hd1, har = run_mtp_variant(name, H_src, **kw)
        results.append((nm, len(all_H), len(hd1), len(har)))
        all_H.append(hd1)
        all_H.append(har)

    H_cat = np.concatenate(all_H, axis=0)
    print(f"Computing logits for all {len(H_cat)} variant vectors in one pass over output.weight...", flush=True)
    L_cat = compute_logits(H_cat)

    print("\n=== AUDIT RESULTS ===")
    print(f"{'Variant':24s} | {'D1_all24':8s} {'D1_gen3':7s} {'MeanP(t1)':9s} {'CosH_d1':8s} | {'AR_d0':10s} {'AR_d1':10s} {'AR_d2':10s}")
    off = 0
    for nm, _, nd1, nar in results:
        L_d1 = L_cat[off:off+nd1]; off += nd1
        L_ar = L_cat[off:off+nar]; off += nar
        P_d1 = softmax(L_d1)
        pred_d1 = L_d1.argmax(axis=1)
        targets = trunk_top1[1:25]
        match_all = (pred_d1 == targets).mean()
        match_gen = (pred_d1[21:24] == targets[21:24]).mean()
        mean_p = float(np.mean([P_d1[i, targets[i]] for i in range(24)]))
        # Cosine of MTP d1 hidden vs true trunk hidden at t=1..24
        hd1_vec = H_cat[off - nar - nd1 : off - nar]
        cos_h = float(np.mean(np.sum(hd1_vec * h_ref[1:25], axis=1) / (np.linalg.norm(hd1_vec, axis=1) * np.linalg.norm(h_ref[1:25], axis=1))))

        # AR steps predicting gen[1]=1073, gen[2]=2731, gen[3]=14852
        ar_strs = []
        for d in range(3):
            tgt = gen[d + 1]
            pred = int(L_ar[d].argmax())
            rk = int((L_ar[d] > L_ar[d, tgt]).sum())
            p_tgt = float(softmax(L_ar[d:d+1])[0, tgt])
            ar_strs.append(f"{'HIT' if pred==tgt else f'r{rk:2d}'}({p_tgt:.2f})")
        print(f"{nm:24s} | {match_all*100:6.1f}%  {match_gen*100:5.1f}%  {mean_p:9.4f} {cos_h:8.4f} | {ar_strs[0]:10s} {ar_strs[1]:10s} {ar_strs[2]:10s}")

    # Also print V0 vs V1 logit agreement
    L_v0_d1 = L_cat[0:24]
    L_v1_d1 = L_cat[27:51]
    agree = (L_v0_d1.argmax(1) == L_v1_d1.argmax(1)).mean()
    print(f"\nV0 (int8 engine) vs V1 (exact FP32) top-1 agreement on 24 positions: {agree*100:.1f}%")

if __name__ == "__main__":
    main()
