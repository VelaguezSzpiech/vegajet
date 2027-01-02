#!/usr/bin/env python3
"""Timeline of one prefill layer pair on the busiest card: which design gives how many tokens per second.
Times per launch: MEASURED on card 0 at 64 and 128 rows (prefill/work/cards/v6-64-c0, v7-64-c0, v7-128-c0), other row counts DERIVED on the line
through both points. Order of work: event simulation with one compute queue and one link (x8, busiest card), nothing else overlaps."""
import argparse, itertools
P = argparse.ArgumentParser(); P.add_argument("--eff", type=float, default=1.0); A = P.parse_args()
LINK = 6.85e3                                  # bytes per us into the x8 card, MEASURED
LAT = 9.8                                      # us, MEASURED (iron-rule)
# part: (us at 64, us at 128), whole-model weights: window layers 30, sparse 12 (positions near 2000), MoE 41
SITE = {"part": (19.6, 20.6), "mix": (130.1, 149.4), "out": (28.0, 42.8), "norm": (12.2, 15.2)}
WIN = {"qa": (112.6, 167.4), "gate": (309.6, 460.5), "kv": (142.7, 241.5), "query": (43.8, 45.2), "q_b": (152.0, 232.2), "k_b": (96.6, 116.6), "turn": (14.8, 17.1),
       "score": (238.7, 296.9), "values": (221.5, 497.2), "v_b": (131.5, 160.1), "gmul": (12.2, 16.1), "out": (394.3, 594.8)}
SP = {"qa": (94.5, 188.8), "gate": (127.0, 253.6), "kv": (143.6, 230.2), "query": (37.0, 37.7), "q_b": (134.3, 157.1), "k_b": (62.3, 94.8), "turn": (14.2, 14.9),
      "score": (308.1, 523.6), "values": (454.1, 719.9), "v_b": (151.6, 132.0), "gmul": (10.8, 12.2), "out": (234.6, 328.0)}
F = {"router": (140.2, 352.0), "rd": (134.5, 165.4), "shgu": (89.6, 110.2), "top": (36.6, 36.8), "act": (10.1, 11.8), "plan": (29.9, 52.0), "gather": (26.6, 43.3),
     "eact": (20.7, 31.6), "shd": (106.9, 123.5), "comb": (22.8, 31.3), "ru": (134.6, 224.5)}
# experts: us per task on card 0 at 128 rows (tasks 201 132 60 104), real task counts from FORECAST.md section 6 (REAL routes)
UP = (742.1 / 201, 325.7 / 132, 132.2 / 60, 206.3 / 104); DN = (431.0 / 201, 188.6 / 132, 71.0 / 60, 111.6 / 104)
TASK = {64: (91.5, 54.0, 52.0, 84.5), 128: (214.3, 79.7, 60.3, 83.0), 256: (468.9, 103.3, 65.2, 82.0), 512: (988.8, 107.3, 59.8, 61.8)}
def line(p, n): b = (p[1] - p[0]) / 64; b = max(b, 0); a = max(p[1] - 128 * b, 0); return a + b * n if n >= 64 else max(a + b * n, p[0] * n / 64 * 0.9)
def experts(n):
    k = sorted(TASK); lo = max([x for x in k if x <= n] or [64]); hi = min([x for x in k if x >= n] or [512]); f = 0 if lo == hi else (n - lo) / (hi - lo)
    t = [TASK[lo][i] * (1 - f) + TASK[hi][i] * f for i in range(4)]; g = min(1.0, n / 64)
    return g * sum(t[i] * (UP[i] + DN[i]) for i in range(4))
DENSE = {"qa", "gate", "kv", "q_b", "k_b", "v_b", "out", "rd", "shgu", "shd", "ru"}
def cost(tab, name, n, d): return line(tab[name], n) / (d["dense"] if name in DENSE else d["router"] if name == "router" else d["core"] if name in ("score", "values") else 1.0)
def layer(sparse, N, d):
    """segments of one half batch: (compute us, bytes that must arrive before the next one)"""
    T = SP if sparse else WIN; own = -(-(N // 32) // 3) * 32 if d["own"] else N; c = lambda t, k, n: sum(cost(t, x, n, d) for x in k)
    e = experts(N) / d["exp"]
    if not d["own"]:
        s = c(SITE, SITE, N); b = 2 * N * 3072 * 4 * d["pack"]
        return [(s + c(T, T, N), b), (s + c(F, F, N) + e, b)]
    # own: token rows of this card (sites, routed_up). Small matrices stay split by ROWS as decode stores them (SplitMode::kBalanced): a third each.
    back = own * 2; third = lambda *k: sum(cost(T if x in T else F, x, N, d) for x in k) / 3; b = 4 * d["pack"]
    ru = cost(F, "ru", own, d); s = c(SITE, SITE, own)
    return [(s + ru, (N - own) * 3072 * b), (third("qa", "kv") + c(T, ("gate",), N), N * 1600 * 0.64 * b),
            (c(T, [k for k in T if k not in ("qa", "kv", "gate")], N), back * 3072 * b), (s, (N - own) * 3072 * b),
            (third("router", "rd") + c(F, ("shgu",), N), N * 2048 * 0.67 * b),
            (c(F, ("top", "act", "plan", "gather", "eact", "shd", "comb"), N) + e, back * (3072 + 1536) * b)]
def run(N, halves, d):
    """N rows per part batch, `halves` part batches run out of step. Returns us per token and idle share of the compute queue."""
    kinds = [l == 0 or l % 4 == 1 for l in range(42)]; seq = []
    for l, sp in enumerate(kinds):
        s = layer(sp, N, d)
        if l == 41 and d["own"]: s = s[:2]                                   # the last layer only fills its cache; the last token goes the decode way
        seq += s
        if l in (1, 11, 21, 31): seq[-1] = (seq[-1][0] + 8.75 * (N / 3 if d["own"] else N) / d["dense"], seq[-1][1])  # Engram, ESTIMATE: 35 us per token and card in FORECAST.md
    at = [0] * halves; ready = [0.0] * halves; q = link = busy = 0.0
    while any(i < len(seq) for i in at):
        h = min((x for x in range(halves) if at[x] < len(seq)), key=lambda x: (max(ready[x], q), at[x]))
        c, b = seq[at[h]]; t0 = max(ready[h], q); q = t0 + c; busy += c; link = max(link, q) + b / LINK; ready[h] = link + LAT; at[h] += 1
    end = max(q, *ready); return end / (N * halves), 1 - busy / end, sum(b for _, b in seq) / LINK / N
D = {
 "A today, exact": dict(own=0, dense=1, router=1, core=1, exp=1, pack=4 / 3),
 "B split by rows, same kernels, exact": dict(own=1, dense=1, router=1, core=1, exp=1, pack=4 / 3),
 "C  + 64-byte cells": dict(own=1, dense=1, router=1, core=1, exp=1, pack=16 / 15),
 "D  + 20-bit integer products (dense 1.45x, experts 1.45x)": dict(own=1, dense=1.45, router=1, core=1, exp=1.45, pack=16 / 15),
 "E  + all of it at 85 % arithmetic (dense 2.4x, experts 1.9x, core 1.5x)": dict(own=1, dense=2.4, router=2, core=1.5, exp=1.9, pack=16 / 15)}
print("tokens per second (us per token | compute queue idle | link us per token)")
for n, d in D.items():
    print(n)
    for N, h in ((128, 1), (96, 2), (192, 1), (192, 2), (256, 2), (384, 2), (192, 3)):
        u, idle, lk = run(N, h, d); print(f"   {h} x {N:3d} rows: {1e6 / u:6.0f} tok/s  ({u:6.0f} us | idle {100 * idle:4.1f} % | link {lk:4.0f})")
print("where the time is, us per token on the busiest card (exact kernels of today, split by rows)")
for N in (128, 192, 256, 384):
    own = -(-(N // 32) // 3) * 32; g = {}; d = D["B split by rows, same kernels, exact"]
    def add(k, v): g[k] = g.get(k, 0) + v / N
    for l in range(42):
        T = SP if l == 0 or l % 4 == 1 else WIN
        for k in T: add("attention core" if k in ("score", "values") else "Q8, split now" if k in ("qa", "kv") else "Q8, all rows" if k in DENSE else "small", cost(T, k, N, d) / (3 if k in ("qa", "kv") else 1))
        add("sites", 2 * sum(line(p, own) for p in SITE.values()))
        if l == 41: continue
        for k in F: add("Q8, split now" if k in ("rd", "ru") else "Q8, all rows" if k in DENSE else "router" if k == "router" else "small", cost(F, k, own if k == "ru" else N, d) / (3 if k in ("router", "rd") else 1))
        add("experts", experts(N))
    print(f"   {N:3d}:", ", ".join(f"{k} {v:.0f}" for k, v in sorted(g.items(), key=lambda x: -x[1])), f"| sum {sum(g.values()):.0f}")
