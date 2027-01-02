#!/usr/bin/env python3
"""Time per step of Qwen4-35B-A3B split over three cards, from the gate's sealed byte tables and measured launch times.
Every constant names its source. A forecast, not a proof of speed: only a card run gives that."""
import json, re, sys
G = "/srv/dev/projects/qwen4-race/gate/math_engine/specs/"
M, HW = json.load(open(G + "models/qwen4_35b_a3b_udq4kxl_tp3.json")), json.load(open(G + "hw/3x_mi50_gfx906.json"))
P = {p["pattern"]: p for p in M["patterns"]}
MB = lambda k: P[k]["bytes_each"] / 1e6
SHARE = max(M["serving_config"]["rank_fractions"]["heads"])          # slowest card: 12 of 32 heads
PEAK = HW["min_gpu_hbm_bw_gbs"] / 1e3 * .95                          # MB/us, gate: six waves per SIMD
FLOOR = 4.1    # us, MEASURED: q4_norm_m1 10362.5 us / 2511, a dependent launch with almost no reading
HEAD = 572.1 / 694    # MB/us, MEASURED: output head on one card
JOIN = 9.8     # us, MEASURED in the Nano engine: exchange that starts while the product before it still runs
routed = M["active_bytes_per_step"]

def experts(m):  # MB per layer on the slowest card: (gate + up, down)
    b = routed[f"M{m}"]["routed_active_per_gpu_bytes"] / 40 / 1e6
    return b * .64, b * .36
def step(m, bw, floor, join, ahead, head_bits):
    """bw MB/us of short products, floor us per dependent launch, ahead: share of the mix weights already in L2."""
    t = lambda mb: floor + mb / bw
    mix = t(MB("blk.N.hc_attn_down_inject.weight") * (1 - ahead)) + t(MB("blk.N.hc_attn_up.weight") * (1 - ahead))
    up, down = experts(m)
    ffn = mix + t(1.05) + t(up + 2.2 * SHARE) + t(down + 1.1 * SHARE) + join
    grow = 1 + .06 * (m - 1)                                          # MEASURED: 8 rows cost about 1.4 x one row in dense products
    gdn = mix + t(25.9 * SHARE) * grow + 2 * floor + 4.19 * SHARE * m / bw + t(8.9 * SHARE) * grow + join
    att = mix + t(19.4 * SHARE) * grow + 3 * floor + t(8.9 * SHARE) * grow + join
    head = floor * 2 + 572.1 / 3 * head_bits / 8 / HEAD + join
    return 30 * (gdn + ffn) + 10 * (att + ffn) + head + 50            # 50 us: embedding, n-gram layer
CASES = {"A  as today, only split": dict(bw=.35, floor=FLOOR, join=JOIN, ahead=0, head_bits=8),
         "B  + fast short products": dict(bw=.65, floor=FLOOR, join=JOIN, ahead=0, head_bits=8),
         "C  + stages started ahead": dict(bw=.65, floor=2.3, join=JOIN, ahead=0, head_bits=8),
         "D  + mix weights in L2": dict(bw=.65, floor=2.3, join=JOIN, ahead=.7, head_bits=8),
         "E  + head packed to 6 bit": dict(bw=.65, floor=2.3, join=JOIN, ahead=.7, head_bits=6.25)}
print(f"slowest card {SHARE:.3f}, reading limit {routed['M1']['total_active_per_gpu_bytes'] / 1e6 / PEAK / 1e3:.2f} ms per token")
for n, c in CASES.items():
    a = step(1, **c) / 1e3
    print(f"{n:28s} raw {a:5.2f} ms {1e3 / a:4.0f} tok/s   4 rows {step(4, **c) / 1e3:5.2f} ms   8 rows {step(8, **c) / 1e3:5.2f} ms {8e6 / step(8, **c):5.0f} tok/s   32 rows {step(32, **c) / 1e3:5.2f} ms {32e6 / step(32, **c):5.0f} tok/s")
# MTP: tokens per step MEASURED on one card, one chat of 96 tokens (first.log); every draft is one attention layer and the head.
def draft(bw, floor, join, ahead, head_bits):
    t = lambda mb: floor + mb / bw
    one = step(1, bw, floor, join, ahead, head_bits)
    head = floor * 2 + 572.1 / 3 * head_bits / 8 / HEAD + join
    return t(8.9) + (one - 50 - head) / 40 + head
print()
for n in ("B  + fast short products", "D  + mix weights in L2"):
    c = CASES[n]
    for k, got in ((1, 95 / 51), (2, 95 / 37), (3, 96 / 30)):
        t = step(k + 1 if k < 2 else k + 1 if k < 3 else 4, **c) + k * draft(**c)
        print(f"{n:28s} MTP {k}: {got:.2f} tokens per step, {t / 1e3:5.2f} ms, {got * 1e6 / t:4.0f} tok/s")
c = CASES["D  + mix weights in L2"]
base = 1e3 / 250 * 1e3
for k, lo, hi in (("bw", .2, .8), ("floor", .5, 6), ("join", 2, 30)):    # limits at which D still gives 250
    f = lambda v: step(1, **{**c, k: v}) <= base
    v = [lo + (hi - lo) * i / 400 for i in range(401)]
    ok = [x for x in v if f(x)]
    print(f"250 tok/s holds for {k} from {min(ok):.2f} to {max(ok):.2f}" if ok else f"250 tok/s never reached by {k} alone")
