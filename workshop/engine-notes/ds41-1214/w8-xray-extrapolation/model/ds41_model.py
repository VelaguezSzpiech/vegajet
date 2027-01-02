#!/usr/bin/env python3
"""DS41-1214 Recipe-B calibrated decode model (offline, pure arithmetic, no GPU).

Every input is either (a) read from DeepSeek-V4.1-Flash-1214 config.json / inference/model.py,
(b) a MEASURED anchor with its source in ANCHORS below, or (c) an explicit MODEL parameter
labelled P/E/O (pessimistic / expected / optimistic).  Nothing here ran on silicon.

Run:  python3 -I ds41_model.py            (prints tables, writes ds41_model_out.json next to itself)
"""
import json, math, os

# ----------------------------------------------------------------------------- geometry (config.json)
D = 5120; L = 40; NH = 64; HD = 512; QL = 1280; OL = 1024; OG = 8
MI = 2304; NE_KEEP = 160; TOPK = 6; VOCAB = 129280; TP = 3
HC = 4; MIXHC = (2 + HC) * HC; HCDIM = HC * D
# --- TP split facts (derived)
assert MI % TP == 0 and MI // TP == 768
vocab_shard = [math.ceil(VOCAB / TP)] + [VOCAB // TP] * 2          # 43094 / 43093 / 43093
heads_max = math.ceil(NH / TP)                                     # 22 (64 heads over 3 ranks = 22/21/21)
og_max = math.ceil(OG / TP)                                        # 3  (8 groups over 3 ranks = 3/3/2)

# ----------------------------------------------------------------------------- bytes per GPU per layer (MB, 1 MB = 1e6 B)
M = 1e6
FP8 = 1.0; W4 = 0.5625            # W4A4_dot8 = 4b + fp16 scale per 32 = 0.5 + 0.0625 B/weight
Q2G64 = 2.5 / 8; Q3G64 = 3.5 / 8  # VJ_Q2/Q3_DOT8, group 64 + one 32-bit metadata word (w2 PREP_REPORT s6, deliberate)
Q2G256 = 2.25 / 8; Q3G256 = 3.25 / 8  # nominal figures in DS41-1214-MEMORY.md (68.12 GiB)

def expert_mb_gpu(q2, q3):
    w13 = 2 * (MI // TP) * D * q2       # w1 + w3 rows split over TP
    w2 = D * (MI // TP) * q3            # w2 K split over TP (K=768)
    return (w13 + w2) / M
exp_g64, exp_g256 = expert_mb_gpu(Q2G64, Q3G64), expert_mb_gpu(Q2G256, Q3G256)
bank_gib = lambda mb_gpu: mb_gpu * TP * NE_KEEP * L * M / 2**30
routed_mb_layer = {"g64": TOPK * exp_g64, "g256": TOPK * exp_g256}

def attn_mb(wq_a, wkv, wq_b, wo_a, wo_b):   # bytes/weight per tensor
    return (6.5536e6 * wq_a + 2.6214e6 * wkv + (QL * NH * HD * heads_max / NH) * wq_b
            + (NH * HD // OG * OG * OL * og_max / OG) * wo_a + (OG * OL * D * og_max / OG) * wo_b) / M
ATTN = {   # per GPU, critical (largest) rank
    "FP8_verbatim(wo_a bf16)": attn_mb(FP8, FP8, FP8, 2.0, FP8),
    "MIX(q_a,kv FP8; q_b,wo_b W4; wo_a FP8)": attn_mb(FP8, FP8, W4, FP8, W4),
    "W4(all W4A4)": attn_mb(W4, W4, W4, W4, W4),
}
SHEXP = {"FP8": 3 * (MI // TP) * D * FP8 / M, "W4": 3 * (MI // TP) * D * W4 / M}
HC_MB = 2 * MIXHC * HCDIM * 4 / M          # fp32, replicated on every rank
ROUTER_MB = NE_KEEP * D * 4 / M            # fp32 gate, replicated
LMHEAD_MB = {"FP8": vocab_shard[0] * D * FP8 / M, "W4": vocab_shard[0] * D * W4 / M}

# ----------------------------------------------------------------------------- measured anchors
ANCHORS = {
 "hbm_peak_GBs": 955.38, "hbm_warm_tp3_GBs": 841.6, "hbm_25GiB_span_GBs": 715.0,          # docs/kb/THEORY.md
 "q8_live_GBs": 865.3, "q4_live_GBs": 678.2,                                              # opus-d PW-25
 "hy4_moe_iq_GBs": 151.0, "qwen_p23_GBs": 93.0, "qwen_head_gemv_GBs": 624.0,              # opus-z / Run4 s4
 "bar0_probe_us_6KiB": 12.09, "ar_fit": "2.5us + bytes/8.7GB/s",                          # THEORY.md / ds-m6-verify-superopt
 "hy4_artile_us_each": 7.7, "aql_gap_us": 4.7,                                            # xray-pass25b (0.647ms/84) / opus-d
 "hy4_norm_hc_us_layer": 2.069e3 / 42, "qwen_m1_gpu_ms": 9.2, "qwen_layers": 40,
 "hy4_m1_final_ms": 12.35, "hy4_layers": 42, "hy4_m6_verify_ms": 52.60, "hy4_dfly2_draft_ms_step": 13.55,
 "qwen_u_meas": 12.62, "qwen_m2_verify_ms": 10.94,
}
qwen_u_indep = 256 * (1 - (1 - 8 / 256) ** 2)
CORR = ANCHORS["qwen_u_meas"] / qwen_u_indep               # 0.81 measured unique-expert correlation factor (M=2)

def u_unique(m, corr):
    return NE_KEEP * (1 - (1 - TOPK / NE_KEEP) ** m) * corr

# ----------------------------------------------------------------------------- M=1 per-layer model (us / layer, critical rank)
# kernel_time = fixed + bytes/BW ; fixed terms include the intra-kernel grid barriers (Hy4 GridBar 1.456 ms/42 = 34.7 us/layer, pass25b)
SC = {  # P / E / O parameter sets
 "P": dict(trunk="FP8_verbatim(wo_a bf16)", shexp="FP8", mhc=75, mla_fix=60, mla_bw=300, mla_extra=20, router=20,
           moe_fix=35, moe_bw=250, sh_fix=20, sh_bw=300, ar=19, gap=4.7 * 4, head_ms=0.50, engram_gpu=0.30,
           eng_stall=0.33, host=0.30),
 "E": dict(trunk="MIX(q_a,kv FP8; q_b,wo_b W4; wo_a FP8)", shexp="W4", mhc=54, mla_fix=45, mla_bw=390, mla_extra=10, router=10,
           moe_fix=25, moe_bw=400, sh_fix=10, sh_bw=300, ar=13, gap=4.7 * 4, head_ms=0.30, engram_gpu=0.20,
           eng_stall=0.05, host=0.20),
 "O": dict(trunk="W4(all W4A4)", shexp="W4", mhc=38, mla_fix=35, mla_bw=500, mla_extra=5, router=4,
           moe_fix=20, moe_bw=600, sh_fix=6, sh_bw=450, ar=8, gap=4.7 * 2, head_ms=0.20, engram_gpu=0.12,
           eng_stall=0.0, host=0.17),
}

def layer_m1(p):
    mla_mb = ATTN[p["trunk"]]
    sh_mb = SHEXP[p["shexp"]]
    t = {
     "mHC+norm (4-stream Sinkhorn, 2x/layer)": p["mhc"],
     "MLA+KV-share+o_lora (+indexer/compressor amortised)": p["mla_fix"] + mla_mb / p["mla_bw"] * 1e3 + p["mla_extra"],
     "router (sqrtsoftplus top-6, 160 exp)": p["router"],
     "6-expert MoE dot8 (Q2 w1/w3, Q3 w2)": p["moe_fix"] + routed_mb_layer["g64"] / p["moe_bw"] * 1e3,
     "shared expert": p["sh_fix"] + sh_mb / p["sh_bw"] * 1e3,
     "BAR0 AllReduce (2/layer)": 2 * p["ar"],
     "AQL gaps (4 boundaries/layer)": p["gap"],
    }
    return t

def m1_total(name):
    p = SC[name]; t = layer_m1(p)
    per_layer = sum(t.values())
    body = per_layer * L / 1e3
    tot = body + p["head_ms"] + p["engram_gpu"] + p["eng_stall"] + p["host"]
    return t, per_layer, body, tot

# ----------------------------------------------------------------------------- M=6 DSpark model
def m6(name, tau, U_mode):
    p = SC[name]; t1, per_layer1, body1, tot1 = m1_total(name)
    corr = {"P": 1.0, "E": CORR, "O": CORR * 0.8}[name]
    U = u_unique(6, corr)
    moe_bw = {"P": 350, "E": 450, "O": 600}[name]
    moe6 = p["moe_fix"] + U * exp_g64 / moe_bw * 1e3                         # us/layer
    moe1 = t1["6-expert MoE dot8 (Q2 w1/w3, Q3 w2)"]
    attn_rows = {"P": 25, "E": 15, "O": 10}[name]                           # us/layer extra for 6 q-rows + indexer
    ar6 = 2 * {"P": 40, "E": 28, "O": 20}[name]                             # 2 AR/layer at 6x payload (2.5us + 6*37KB/8.7GB/s)
    hc6 = p["mhc"] * {"P": 1.25, "E": 1.10, "O": 1.05}[name]
    per_layer6 = per_layer1 - moe1 - 2 * p["ar"] - p["mhc"] + moe6 + ar6 + hc6 + attn_rows
    body6 = per_layer6 * L / 1e3
    head6 = p["head_ms"] + {"P": 0.15, "E": 0.08, "O": 0.05}[name]
    # engram M=6: 144 layer-1 rows at 74-101k rows/s minus window (host-pre 0.17 + L0@M=6)
    rows_rate = {"P": 74e3, "E": 87e3, "O": 101e3}[name]
    l0_m6 = per_layer6 / 1e3
    eng_stall6 = max(0.0, 144 / rows_rate * 1e3 + 0.08 - (0.17 + l0_m6))
    verify = body6 + head6 + p["engram_gpu"] + eng_stall6 + p["host"]
    draft = {"P": 7.0, "E": 2.6, "O": 1.8}[name]                            # DSpark 3-layer; P = Hy4-DFly2-like unsharded rate
    step = verify + draft
    return dict(U=U, moe6_us=moe6, per_layer6_us=per_layer6, verify_ms=verify, draft_ms=draft, eng_stall_ms=eng_stall6,
                step_ms=step, tau=tau, tok_s=tau / step * 1e3, m1_ms=tot1, m1_tok_s=1e3 / tot1,
                breakeven_tau=step / tot1)


def draft_breakdown(name="E"):
    p = SC[name]
    ex = 128 * (1 - (1 - 3 / 128) ** 5) * 0.8           # unique experts for 5 block rows x top-3, corr 0.8 (Qwen-measured factor)
    moe = p["moe_fix"] + ex * exp_g64 / 450 * 1e3       # assumes drafter experts are packed like the backbone (Q2/Q3 g64) -- UNVERIFIED
    lay = p["mhc"] * 1.05 + ATTN[p["trunk"]] / p["mla_bw"] * 1e3 + p["mla_fix"] + p["mla_extra"] + 8 + moe + \
          p["sh_fix"] + SHEXP[p["shexp"]] / p["sh_bw"] * 1e3 + 2 * 24 + p["gap"]
    head = 0.35; markov = 0.08; host = 0.30
    return dict(unique_experts=ex, moe_us=moe, layer_us=lay, three_layers_ms=3 * lay / 1e3, lm_head_tropical_ms=head,
                markov_ms=markov, host_handoff_ms=host, modelled_ms=3 * lay / 1e3 + head + markov + host)

def engram_breakeven(rate_rows_s, window_ms, rows, first_lat_ms=0.08):
    allowed = max(0.0, (window_ms - first_lat_ms) * 1e-3 * rate_rows_s)
    return max(0.0, 1 - allowed / rows)

if __name__ == "__main__":
    out = {"geometry": dict(vocab_shard=vocab_shard, heads_max=heads_max, og_max=og_max,
                            exp_mb_gpu_g64=exp_g64, exp_mb_gpu_g256=exp_g256,
                            bank_gib_g64=bank_gib(exp_g64), bank_gib_g256=bank_gib(exp_g256),
                            routed_mb_layer=routed_mb_layer, attn_mb=ATTN, shexp_mb=SHEXP, hc_mb=HC_MB,
                            router_mb=ROUTER_MB, lmhead_mb=LMHEAD_MB, corr=CORR, qwen_u_indep=qwen_u_indep,
                            u_indep_m6=u_unique(6, 1.0), u_corr_m6=u_unique(6, CORR))}
    print("== geometry ==")
    for k, v in out["geometry"].items():
        print(f"  {k}: {v}")
    # per-GPU bytes / token
    def bytes_tok(trunk, shexp, lm, router_scale=1.0):
        routed = routed_mb_layer["g64"] * L
        parts = {"routed experts (6 x Q2/Q3 g64)": routed, "attention trunk": ATTN[trunk] * L, "shared expert": SHEXP[shexp] * L,
                 "mHC fn (fp32, replicated)": HC_MB * L, "router (fp32, replicated)": ROUTER_MB * L * router_scale,
                 "LM head shard": LMHEAD_MB[lm], "indexer+compressor+KV (est.)": 60.0}
        return parts, sum(parts.values())
    out["bytes"] = {}
    for nm, (tr, sh, lm) in {"P": ("FP8_verbatim(wo_a bf16)", "FP8", "FP8"), "E": ("MIX(q_a,kv FP8; q_b,wo_b W4; wo_a FP8)", "W4", "W4"),
                             "O": ("W4(all W4A4)", "W4", "W4")}.items():
        parts, tot = bytes_tok(tr, sh, lm)
        out["bytes"][nm] = dict(parts=parts, total_mb=tot)
        print(f"\n== bytes/GPU/token [{nm}] total {tot:.0f} MB ==")
        for k, v in parts.items():
            print(f"   {k:38s} {v:8.1f} MB")
        for bw in (715.0, 841.6):
            print(f"   floor @ {bw} GB/s: {tot / bw:.2f} ms")
    out["m1"] = {}
    for nm in "PEO":
        t, pl, body, tot = m1_total(nm)
        by = out["bytes"][nm]["total_mb"]
        out["m1"][nm] = dict(layer=t, per_layer_us=pl, body_ms=body, total_ms=tot, tok_s=1e3 / tot,
                             eff_GBs=by / tot, floor_715_ms=by / 715.0, floor_841_ms=by / 841.6)
        print(f"\n== M=1 [{nm}] per layer {pl:.0f} us, x40 = {body:.2f} ms, total {tot:.2f} ms = {1e3 / tot:.1f} tok/s, eff {by / tot:.0f} GB/s ==")
        for k, v in t.items():
            print(f"   {k:55s} {v:7.1f} us/layer  x40 = {v * L / 1e3:6.2f} ms")
        p = SC[nm]
        print(f"   head {p['head_ms']:.2f} | engram gpu {p['engram_gpu']:.2f} + stall {p['eng_stall']:.3f} | host {p['host']:.2f} ms")
    out["m6"] = {}
    for nm in "PEO":
        out["m6"][nm] = {}
        for tau in (1.9, 2.5, 3.0, 3.5, 4.0):
            r = m6(nm, tau, "corr"); out["m6"][nm][str(tau)] = r
        r = out["m6"][nm]["3.0"]
        print(f"\n== M=6 [{nm}] U={r['U']:.1f} moe6={r['moe6_us']:.0f}us/layer per-layer {r['per_layer6_us']:.0f}us verify {r['verify_ms']:.2f} ms "
              f"(engram stall {r['eng_stall_ms']:.2f}) draft {r['draft_ms']:.1f} step {r['step_ms']:.2f} ms ; M=1 {r['m1_tok_s']:.1f} tok/s ; breakeven tau {r['breakeven_tau']:.2f}")
        for tau in (1.9, 2.5, 3.0, 3.5, 4.0):
            x = out["m6"][nm][str(tau)]
            print(f"     tau={tau}: {x['tok_s']:.1f} tok/s  ({x['tok_s'] / x['m1_tok_s']:.2f}x raw)")
    out["draft_E"] = draft_breakdown("E"); print("\ndraft_E", out["draft_E"])
    tE = out["m1"]["E"]["total_ms"]; l0_1 = out["m1"]["E"]["per_layer_us"] / 1e3
    out["engram_hit_rate_needed"] = {
        "M1_window=w5 0.15ms @74k": engram_breakeven(74e3, 0.15, 24),
        "M1_window=host0.17+L0 @87k": engram_breakeven(87e3, 0.17 + l0_1, 24),
        "M6_window=w5 0.15ms @87k": engram_breakeven(87e3, 0.15, 144),
        "M6_window=host0.17+L0(M6) @87k": engram_breakeven(87e3, 0.17 + out["m6"]["E"]["3.0"]["per_layer6_us"] / 1e3, 144)}
    print("engram hit-rate needed", out["engram_hit_rate_needed"])
    h = ANCHORS["hy4_m6_verify_ms"] / ANCHORS["hy4_m1_final_ms"]
    out["hy4_ratio_sens"] = {str(t): dict(verify=h * tE, step=h * tE + 2.6 + 0.0, tok_s=t / (h * tE + 2.6) * 1e3) for t in (2.5, 3.0, 3.5, 4.0)}
    out["hy4_ratio_sens"]["breakeven_tau"] = (h * tE + 2.6) / tE
    print("hy4-ratio sens", out["hy4_ratio_sens"])
    # M=6 per-layer component table (E)
    pE = SC["E"]; t1 = layer_m1(pE); r = out["m6"]["E"]["3.0"]
    out["m6_layer_E"] = {"mHC+norm": pE["mhc"] * 1.10, "MLA+o_lora (+6 q rows)": t1["MLA+KV-share+o_lora (+indexer/compressor amortised)"] + 15,
        "router": t1["router (sqrtsoftplus top-6, 160 exp)"], "MoE (U=%.1f unique)" % r["U"]: r["moe6_us"],
        "shared expert": t1["shared expert"], "BAR0 AR (2 x 28us)": 56.0, "AQL gaps": t1["AQL gaps (4 boundaries/layer)"]}
    print("m6 layer E", out["m6_layer_E"], sum(out["m6_layer_E"].values()))
    # Hy4-measured structural ratios as an independent cross-check
    r_m6 = ANCHORS["hy4_m6_verify_ms"] / ANCHORS["hy4_m1_final_ms"]
    out["xcheck"] = dict(hy4_m6_over_m1_measured=r_m6, hy4_m1_ms_per_layer=ANCHORS["hy4_m1_final_ms"] / 42 * 1e3,
                         qwen_m1_us_per_layer=ANCHORS["qwen_m1_gpu_ms"] / 40 * 1e3)
    print("\nxcheck", out["xcheck"])
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ds41_model_out.json"), "w"), indent=1, default=str)
