#!/usr/bin/env python3
"""W76 prefill roofline model for DS4.1-Flash-1214 on 3x MI50 (TP3, rank 0 = 24 heads).

This is a model, not a measurement. Every time is per rank, per 256 prefill tokens,
averaged over one uncached prefill of context length L, so tok/s = 256 / t.

Columns:
  GMAC     multiply-accumulates in one 256-token slice (per rank)
  HBM GB   unavoidable HBM traffic at chunk size M (unique weights / chunk + activations)
  roof ms  max(compute at instruction peak, HBM at 840 GB/s, AR link time)
  cur ms   estimate for the current repo kernels (efficiency from the W76 audit)
  w76 ms   with the two W76 kernels in this deliverable (q4_rt + idx_score_i8_m)
  plan ms  with the designed but not yet implemented fixes in REPORT.md §5
"""
import sys

# ---- hardware (one MI50, gfx906 @ ~1.746 GHz, 60 CU) --------------------------------
T = 1e12
PEAK = {"fp32": 6.7 * T, "dot2": 13.4 * T, "dp4a": 26.8 * T, "dot8": 53.6 * T}
HBM = 840e9          # measured stream (doctor --bench)
L2BW = 1.8e12        # L2 -> CU
L1BW = 64 * 60 * 1.746e9   # 6.7 TB/s TA/L1 return
P2P = 6.85e9         # peer-BAR write, pairs touching card B (x8 slot) bound the ring

# ---- model (config.json text_config) ------------------------------------------------
D, QL, HD, OL, OG = 5120, 1280, 512, 1024, 8
LAYERS = 40
RATIO = [0, 0] + [2] * 18 + [1] * 20
IDX_SRC = [2, 8, 14, 20, 24, 28, 32, 36]
IDX_H, IDX_D, TOPK, WIN = 32, 128, 512, 128
HEADS_R0 = 24                      # 24/16/24 split, rank 0 is the slow rank
FF_R = 768                         # 2304 / 3 per rank
TOPK_E = 6 + 1                     # routed + shared
MOE_W_GB_LAYER = 0.709             # unique q3 expert bytes per rank per layer (W76 audit)
AR_PER_256 = 80                    # BAR0 collectives per 256 tokens (W75 capture)


def per_tok_mac():
    m = {}
    m["dual wq_a+wkv (w4a8_lds)"] = LAYERS * D * (QL + HD)
    m["wq_b (q4)"] = LAYERS * QL * HEADS_R0 * HD
    m["wo_a olora (w4_v2)"] = LAYERS * (HEADS_R0 // 8) * (8 * HD) * OL
    m["wo_b (q4)"] = LAYERS * (HEADS_R0 // 8) * OL * D
    m["idx q_b (q4)"] = len(IDX_SRC) * QL * IDX_H * IDX_D
    m["moe grouped q3"] = LAYERS * TOPK_E * 3 * D * FF_R
    rows = sum(WIN if r == 0 else WIN + TOPK for r in RATIO)
    m["csa attn"] = HEADS_R0 * 2 * HD * rows
    return m


def idx_mac_per_tok(L):
    # replicated on every rank; average position over a full prefill = L/2
    p = L / 2
    return sum(IDX_H * IDX_D * p / RATIO[l] for l in IDX_SRC)


def weight_gb(name):
    """unique weight bytes per rank per 40-layer pass (q4 = 0.5 B + scales ~6%)"""
    q4 = 0.53
    return {
        "dual wq_a+wkv (w4a8_lds)": LAYERS * D * (QL + HD) * q4,
        "wq_b (q4)": LAYERS * QL * HEADS_R0 * HD * q4,
        "wo_a olora (w4_v2)": LAYERS * (HEADS_R0 // 8) * 8 * HD * OL * q4,
        "wo_b (q4)": LAYERS * (HEADS_R0 // 8) * OL * D * q4,
        "idx q_b (q4)": len(IDX_SRC) * QL * IDX_H * IDX_D * q4,
        "moe grouped q3": LAYERS * MOE_W_GB_LAYER * 1e9,
    }.get(name, 0.0) / 1e9


ENGINE = {
    "dual wq_a+wkv (w4a8_lds)": "dp4a", "wq_b (q4)": "dot8", "wo_a olora (w4_v2)": "dot8",
    "wo_b (q4)": "dot8", "idx q_b (q4)": "dot8", "moe grouped q3": "dp4a",
    "csa attn": "fp32", "idx score": "fp32",
}


def table(M, L):
    s = 256.0                       # tokens per row of the table
    rows = []
    mac = per_tok_mac()
    for name, mt in mac.items():
        g = mt * s
        wgb = weight_gb(name) * (s / M)          # weights streamed once per chunk of M
        hbm = wgb
        comp = g / PEAK[ENGINE[name]]
        roof = max(comp, hbm * 1e9 / HBM)
        # --- current kernels ------------------------------------------------------------
        if name == "wq_b (q4)" or name == "wo_b (q4)" or name == "idx q_b (q4)":
            # 4-token tiles, row block fastest grid axis: whole matrix re-streamed per tile
            cur = max(weight_gb(name) * (s / 4) * 1e9 / HBM, g / (0.22 * PEAK["dot8"]))
            w76 = g * 0.25 / L1BW + hbm * 1e9 / HBM          # 2 B per dot8 through L1
            plan = w76
        elif name == "wo_a olora (w4_v2)":
            cur = weight_gb(name) * s * 1e9 / HBM            # per-token GEMV re-stream
            w76 = cur
            plan = max(g / (0.4 * PEAK["dot8"]), hbm * 1e9 / HBM)  # 16-token tiles
        elif name == "dual wq_a+wkv (w4a8_lds)":
            cur = g / (0.67 * 0.55 * PEAK["dp4a"])            # LDS-bound, 2 barriers/K32
            w76 = cur
            plan = cur
        elif name == "moe grouped q3":
            # audit: ~4 ms/layer at M=256 (L1 activation re-fetch, <=8-token weight reuse)
            cur = 4.0e-3 * LAYERS
            w76 = cur
            plan = max(g / (0.55 * PEAK["dp4a"]), hbm * 1e9 / HBM)
        elif name == "csa attn":
            # one WG per (head, query): KV rows decoded and re-read by all 24 heads
            cur = g / (0.27 * PEAK["fp32"])
            w76 = cur
            plan = g / (0.45 * PEAK["dot2"])  # flash-MQA: decode once, 64-q x 24-head tiles
        rows.append((name, g / 1e9, hbm, roof * 1e3, cur * 1e3, w76 * 1e3, plan * 1e3))
    # indexer score (replicated): context dependent
    g = idx_mac_per_tok(L) * s
    comp = g / PEAK["dp4a"]
    cur = g / 1.12e12                         # audit: L1/latency bound + WG dispatch
    w76 = g / 13.0e12                         # i8 tile kernel, ~48% of dp4a peak (projected)
    rows.append(("idx score", g / 1e9, 0.0, comp * 1e3, cur * 1e3, w76 * 1e3, w76 * 1e3))
    # indexer select (radix over L/ratio scores, ~3 passes, spills L2 above ~16K)
    sb = s * sum(L / 2 / RATIO[l] for l in IDX_SRC) * 4 * 3
    bw = L2BW if L <= 16384 else HBM
    sel = sb / bw
    rows.append(("idx select", 0.0, sb / 1e9, sel * 1e3, sel * 1e3, sel * 1e3, sel * 1e3))
    # all-reduce: 2*(2/3)*M*D*2 B per AR over the x8 link; count per 256 tokens is fixed
    ar_bytes = 2 * (2 / 3) * s * D * 2
    ar = AR_PER_256 * ar_bytes / P2P
    lat = AR_PER_256 * (s / M) * 20e-6
    rows.append(("BAR0 all-reduce x80", 0.0, 0.0, ar * 1e3, (ar + lat) * 1e3,
                 (ar + lat) * 1e3, 0.4 * (ar + lat) * 1e3))   # plan: overlap 60% with compute
    rows.append(("misc (norm/hc/router/rope/drains)", 0.0, 0.0, 2.0, 10.0 + 40 * 0.15 * (256 / M),
                 10.0 + 40 * 0.15 * (256 / M), 6.0))
    return rows


def fmt(M, L):
    rows = table(M, L)
    out = [f"\n#### M={M}, L={L//1024}K (per rank, per 256 tokens)\n",
           "| kernel | GMAC | HBM GB | roof ms | cur ms | w76 ms | plan ms |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    tot = [0.0] * 4
    for n, g, h, r, c, w, p in rows:
        out.append(f"| {n} | {g:.1f} | {h:.2f} | {r:.1f} | {c:.1f} | {w:.1f} | {p:.1f} |")
        for i, v in enumerate((r, c, w, p)):
            tot[i] += v
    out.append(f"| **total** | | | **{tot[0]:.0f}** | **{tot[1]:.0f}** | **{tot[2]:.0f}** | **{tot[3]:.0f}** |")
    out.append(f"| **tok/s** | | | {256e3/tot[0]:.0f} | {256e3/tot[1]:.0f} | {256e3/tot[2]:.0f} | {256e3/tot[3]:.0f} |")
    ar = next(r for n, g, h, r, c, w, p in rows if n.startswith("BAR0"))
    return "\n".join(out), tot + [tot[0] - ar]


if __name__ == "__main__":
    summary = ["| M | L | roof tok/s (AR serial) | roof tok/s (AR hidden) | cur tok/s | w76 tok/s | plan tok/s |",
               "|---|---|---:|---:|---:|---:|---:|"]
    body = []
    for M in (256, 512):
        for L in (4096, 32768, 131072):
            t, tot = fmt(M, L)
            body.append(t)
            summary.append(f"| {M} | {L//1024}K | " + " | ".join(f"{256e3/x:.0f}" for x in (tot[0], tot[4], tot[1], tot[2], tot[3])) + " |")
    print("\n".join(summary))
    print("\n".join(body))
