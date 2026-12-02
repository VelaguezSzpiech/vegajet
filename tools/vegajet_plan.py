#!/usr/bin/env python3
"""
vegajet_plan.py -- reference prototype of the VegaJet AutoPack + AutoCut planner
and the `vegajet fit` model advisor.  Pure Python 3.8+, no dependencies.

It answers two questions for ANY mix of supported AMD cards:
  plan : "How do I pack/prune/offload model X on my rig to hit >=90% speed and
          >=98% quality?"
  fit  : "Which models can I run on this rig, how fast, and how smart?"

IMPORTANT: every quality number below is a PLACEHOLDER curve until vj-eval
produces measured per-model curves.  Throughput is a roofline model calibrated
to the measured v0.1.2 point (Ornith-122B, 3x MI50 32GB, 175.6 tok/s).

Examples
  python3 vegajet_plan.py fit  --gpus mi50-32:3 --ram-bw 40
  python3 vegajet_plan.py plan --model qwen3-235b-a22b --gpus mi50-32:3 --ram-gb 128 --ram-bw 40
  python3 vegajet_plan.py plan --model deepseek-v3-671b --gpus mi50-32:4,mi60:4 --ram-gb 512 --ram-bw 150
"""
import argparse, math, sys

# --------------------------------------------------------------------------
# Hardware database.  bw = measured-class sustained HBM GB/s (not peak).
# isa tier: 1 = gfx906 shared kernels, 2 = gfx908 port, 3 = gfx900 fallback.
GPUS = {
  #  key          name                    vram  bw    cu   isa      tier ecc
  "mi50-32":   ("Instinct MI50 32GB",     32.0, 790,  60, "gfx906", 1, True),
  "mi50-16":   ("Instinct MI50 16GB",     16.0, 790,  60, "gfx906", 1, True),
  "mi60":      ("Instinct MI60 32GB",     32.0, 810,  64, "gfx906", 1, True),
  "pro-vii":   ("Radeon Pro VII 16GB",    16.0, 780,  60, "gfx906", 1, False),
  "radeon-vii":("Radeon VII 16GB",        16.0, 780,  60, "gfx906", 1, False),
  "mi100":     ("Instinct MI100 32GB",    32.0, 1000, 120,"gfx908", 2, True),
  "mi25":      ("Instinct MI25 16GB",     16.0, 380,  64, "gfx900", 3, True),
}
VRAM_RESERVE_GB = 1.6         # runtime, workspace, scratch per card
AR_US = {1: 0.0, 2: 7.72, 3: 11.78, 4: 15.5, 5: 19, 6: 22, 7: 25, 8: 28}  # 2,3 measured
BW_EFF = 0.85                 # default fraction of HBM bandwidth a decode step achieves (unmeasured ISAs)
# Measured per ISA: the VegaJet runner's decode efficiency, fitted on ONE measurement and validated held-out.
# gfx906: Ornith-122B TP=2 raw M=1 = 140.32 tok/s (rig 2026-12-02, gate-b6/tp2.json) -> 0.508; the TP=3 run it
# was not fitted on (177.87 tok/s) is then predicted at 167.2 (6.0 % low). Refit when the runner changes.
BW_EFF_ISA = {"gfx906": 0.508}

def effective_bw(cards):
    """Aggregate decode bandwidth: each card's HBM bandwidth times its ISA's measured efficiency."""
    return sum(GPUS[c][2] * BW_EFF_ISA.get(GPUS[c][4], BW_EFF) for c in cards)

# --------------------------------------------------------------------------
# Model database (public pre-2026 specs; add catalog entries for newer ones).
# total/active in billions; expert_frac = share of params in routed experts.
MODELS = {
  # key                 name                     total  active layers experts topk expert_frac ctx_kv_kb_per_tok
  "ornith-122b":      ("Ornith-122B (A10B hybrid)", 122, 10.0, 48, 256, 8, 0.93, 24),
  "qwen3-235b-a22b":  ("Qwen3-235B-A22B",          235, 22.0, 94, 128, 8, 0.94, 188),
  "deepseek-v3-671b": ("DeepSeek-V3 671B-A37B",    671, 37.0, 61, 256, 8, 0.96, 70),
  "glm-4.5-air":      ("GLM-4.5-Air 106B-A12B",    106, 12.0, 46, 128, 8, 0.90, 184),
  "gpt-oss-120b":     ("gpt-oss-120b",             117,  5.1, 36, 128, 4, 0.95, 72),
  "qwen3-30b-a3b":    ("Qwen3-30B-A3B",             30,  3.3, 48, 128, 8, 0.90, 96),
  "llama-3.3-70b":    ("Llama-3.3-70B (dense)",     70, 70.0, 80,   0, 0, 0.00, 320),
  "qwen3-32b":        ("Qwen3-32B (dense)",         32, 32.0, 64,   0, 0, 0.00, 256),
}

# Quant ladder: (name, bits-per-weight, PLACEHOLDER quality retention)
QUANTS = [
  ("VJ_Q8_DP4A",   8.5, 0.999),
  ("Q6_K",         6.56,0.997),
  ("Q5_K",         5.5, 0.994),
  ("VJ_Q4_DOT8",   4.5, 0.985),
  ("VJ_IQ_PACKED", 3.5, 0.965),
  ("VJQ3_DOT8",    3.25,0.955),
  ("VJQ2_DOT8",    2.35,0.900),
]

# Source-precision ceiling: repacking can never add information the GGUF lacks.
NATIVE_MAX_BPW = {"gpt-oss-120b": 4.25}

def prune_quality(p):
    """PLACEHOLDER retention after pruning fraction p of routed experts.
    Shape chosen so 25% -> ~0.985, 50% -> ~0.94 (in line with published
    REAP/RAZOR-class claims).  Replace with measured vj-eval curve per model."""
    return 1.0 - 0.24 * p * p

def cold_traffic_share(c, gamma=2.2):
    """Share of routed-expert activations that land in the coldest fraction c
    of experts.  Zipf-like skew; gamma is measured per model from router stats."""
    return c ** gamma

# --------------------------------------------------------------------------
def parse_gpus(spec):
    cards = []
    for part in spec.split(","):
        key, _, n = part.partition(":")
        key = key.strip().lower()
        if key not in GPUS:
            sys.exit(f"unknown gpu '{key}'. known: {', '.join(GPUS)}")
        cards += [key] * int(n or 1)
    if len({GPUS[c][4] for c in cards}) > 1:
        print("! mixed ISAs in one tensor-parallel group are not supported; "
              "planner treats them as separate pipeline stages (slower).", file=sys.stderr)
    return cards

def rig(cards):
    vram = sum(GPUS[c][1] - VRAM_RESERVE_GB for c in cards)
    bw = sum(GPUS[c][2] for c in cards)            # asymmetric BW-proportional sharding
    n = len(cards)
    return vram, bw, n

def decode_ms(active_gb, layers, n, eff_bw, dense):
    t_mem = active_gb / eff_bw * 1000.0          # eff_bw = effective_bw(cards): efficiency already applied
    t_ar = (2 * layers * AR_US.get(n, 28)) / 1000.0
    t_fixed = layers * 0.037                        # calibrated: dispatch/attn/GDN overhead
    return t_mem + t_ar + t_fixed

def plan(model_key, cards, ram_gb, ram_bw, ctx_tokens=32768, quality_floor=0.98, speed_floor=0.90):
    name, total, active, layers, experts, topk, efrac, kv_kb = MODELS[model_key]
    vram, bw, n = rig(cards)
    eff_bw = effective_bw(cards)
    dense = experts == 0
    kv_gb = kv_kb * ctx_tokens / 1024 / 1024 * 0.53   # q8_0 KV
    budget = vram - kv_gb
    cap = NATIVE_MAX_BPW.get(model_key, 99)
    ladder = [q for q in QUANTS if q[1] <= cap + 0.3 and q[2] >= quality_floor]
    if not ladder:
        return name, None, (vram, bw, n)
    # Reference = smallest quant that still meets the quality floor, fully in VRAM.
    ref_bpw = min(q[1] for q in ladder)
    t_base = decode_ms(active * ref_bpw / 8, layers, n, eff_bw, dense)
    best = None
    for qname, bpw, qret in ladder:
        size = total * bpw / 8
        act = active * bpw / 8
        prune_steps = [0.0] if dense else [i / 100 for i in range(0, 61, 5)]
        for p in prune_steps:
            q = qret * prune_quality(p)
            if q < quality_floor:
                break
            kept = size * (1 - efrac * p)
            overflow = max(0.0, kept - budget)
            if dense and overflow > 0:
                break
            if overflow > ram_gb * 0.85:
                continue
            expert_gb = kept * efrac if not dense else kept
            cold_frac = min(1.0, overflow / expert_gb) if expert_gb else 0
            miss = cold_traffic_share(cold_frac)
            routed_act = act * efrac
            t_cpu = miss * routed_act / ram_bw * 1000.0 if miss else 0
            p_layer_miss = 1 - (1 - miss) ** max(topk, 1) if miss else 0
            t_sync = layers * p_layer_miss * 0.015      # 15 us PCIe round trip
            t = max(decode_ms(act, layers, n, eff_bw, dense), t_cpu) + t_sync
            speed = t_base / t
            cand = dict(quant=qname, bpw=bpw, prune=p, quality=q, size=kept,
                        vram_used=min(kept, budget) + kv_gb, offload=overflow,
                        miss=miss, tok_s=1000 / t, speed=speed, kv_gb=kv_gb)
            ok = speed >= speed_floor
            score = (ok, q if ok else speed, -p)
            if best is None or score > best[0]:
                best = (score, cand)
            if ok:
                break   # least pruning that meets speed at this quant
    return name, best[1] if best else None, (vram, bw, n)

# --------------------------------------------------------------------------
def cmd_plan(a):
    cards = parse_gpus(a.gpus)
    name, c, (vram, bw, n) = plan(a.model, cards, a.ram_gb, a.ram_bw, a.ctx, a.quality, a.speed)
    print(f"Rig     : {n} card(s) [{a.gpus}]  usable VRAM {vram:.1f} GB  agg BW {bw} GB/s  "
          f"host RAM {a.ram_gb} GB @ {a.ram_bw} GB/s")
    print(f"Model   : {name}   context {a.ctx} tok")
    if not c:
        print("Result  : NO PLAN meets the quality floor on this rig. Add cards/RAM or lower --quality.")
        return
    flag = "OK " if c["speed"] >= a.speed and c["quality"] >= a.quality else "MISS"
    print(f"Plan    : {c['quant']} ({c['bpw']} bpw)  prune {c['prune']*100:.0f}% of routed experts")
    print(f"Memory  : weights {c['size']:.1f} GB  KV {c['kv_gb']:.1f} GB  "
          f"offload to RAM {c['offload']:.1f} GB  cold-hit rate {c['miss']*100:.2f}%")
    print(f"Predict : {c['tok_s']:.0f} tok/s raw decode = {c['speed']*100:.0f}% of all-VRAM speed   "
          f"quality {c['quality']*100:.1f}% of reference   [{flag}]")
    print("Note    : quality figures are placeholder curves until vj-eval measures this model.")

def cmd_fit(a):
    cards = parse_gpus(a.gpus)
    vram, bw, n = rig(cards)
    print(f"Rig: {n} card(s) [{a.gpus}]  usable VRAM {vram:.1f} GB  agg BW {bw} GB/s  "
          f"RAM {a.ram_gb} GB @ {a.ram_bw} GB/s\n")
    print(f"{'model':32} {'plan':14} {'prune':>5} {'offload':>8} {'tok/s':>6} {'speed':>6} {'quality':>7}")
    rows = []
    for k in MODELS:
        name, c, _ = plan(k, cards, a.ram_gb, a.ram_bw, a.ctx, a.quality, a.speed)
        rows.append((name, c))
    rows.sort(key=lambda r: -(r[1]["tok_s"] if r[1] else -1))
    for name, c in rows:
        if not c:
            print(f"{name:32} {'does not fit':14}")
            continue
        mark = "" if c["speed"] >= a.speed else "  (below speed floor)"
        print(f"{name:32} {c['quant']:14} {c['prune']*100:4.0f}% {c['offload']:6.1f}GB "
              f"{c['tok_s']:6.0f} {c['speed']*100:5.0f}% {c['quality']*100:6.1f}%{mark}")
    print("\nquality = placeholder retention vs. the unquantized model; replace with vj-eval data.")

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("plan", "fit"):
        s = sub.add_parser(nm)
        s.add_argument("--gpus", default="mi50-32:3", help="e.g. mi50-32:3 or mi50-16:2,mi60:1")
        s.add_argument("--ram-gb", type=float, default=128)
        s.add_argument("--ram-bw", type=float, default=40, help="sustained host DDR GB/s")
        s.add_argument("--ctx", type=int, default=32768)
        s.add_argument("--quality", type=float, default=0.98)
        s.add_argument("--speed", type=float, default=0.90)
        if nm == "plan":
            s.add_argument("--model", required=True, choices=list(MODELS))
    a = ap.parse_args()
    {"plan": cmd_plan, "fit": cmd_fit}[a.cmd](a)

if __name__ == "__main__":
    main()
