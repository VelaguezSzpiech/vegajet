#!/usr/bin/env python3
"""Why Q8 prefill products are slower on the card than simulated. MEASURED launches (prefill v7-128-c0, v7-64-c0, own ov1) against two models:
A arithmetic + fixed cost per launch; B = A + scalar cache misses. x is read by scalar loads, 2 lines of 64 bytes per column and wave. The scalar cache (16 KB)
is shared by up to 3 units, 24 caches a card (KFD topology). Waves of one launch with the same x lines: gx. Expected misses if the waves fall anywhere: DERIVED."""
import numpy as np
C = 24; CLK = 1725.
# name, waves with the same x (gx), other waves (gy), columns per wave, us
R = [("gate|qa|ik 128", 104, 24, 512, 627.9), ("kv_a 128", 9, 96, 128, 241.5), ("q_b 128", 88, 8, 512, 232.2), ("out 128", 48, 44, 512, 594.8), ("gate sparse 128", 60, 24, 512, 441.9),
     ("kv_a sparse", 9, 96, 128, 257.6), ("q_b sparse", 44, 16, 256, 155.6), ("out sparse", 48, 24, 470, 328.9), ("rd|sh 128", 40, 24, 512, 275.6), ("shared down 128", 48, 16, 128, 123.5), ("routed_up 128", 48, 12, 512, 224.5),
     ("rd|sh 64", 40, 12, 512, 224.1), ("shared down 64", 48, 16, 64, 106.9), ("routed_up 64", 48, 12, 256, 134.6), ("ov1 96", 24, 36, 256, 174.6), ("ov1 128", 24, 24, 512, 229.4)]
def cols(r):
    n, gx, gy, ch, us = r; w = gx * gy
    alu = w * ch * 32 * 1.06 * 4 / 240 / CLK                       # us at 100 % arithmetic (4 cycles per instruction and SIMD, 240 SIMDs); 32 tokens per wave and column
    line = 2 * ch * w / C / CLK                                    # scalar loads per cache, us per cycle each
    miss = 2 * ch * gy * C * (1 - (1 - 1 / C) ** gx) / C / CLK     # of them the first in their cache
    batches = -(-w // 960)                                         # rounds of waves, 16 per unit
    return alu, line, miss, batches, us
T = np.array([cols(r) for r in R]); us = T[:, 4]
def fit(X):
    best = None                                                   # non-negative least squares on relative errors, by leaving columns out
    from itertools import combinations
    for k in range(1, X.shape[1] + 1):
        for s in combinations(range(X.shape[1]), k):
            c, *_ = np.linalg.lstsq(X[:, s] / us[:, None], np.ones(len(us)), rcond=None)
            if (c < 0).any(): continue
            e = np.abs(X[:, s] @ c / us - 1).mean()
            if best is None or e < best[0]: best = (e, s, c)
    f = np.zeros(X.shape[1]); f[list(best[1])] = best[2]; return f
def loo(X): return np.array([X[i] @ _f(X, i) for i in range(len(us))])
def _f(X, i):
    global us; keep = us; us = np.delete(us, i); f = fit(np.delete(X, i, 0)); us = keep; return f
one = np.ones(len(us)); A = np.c_[T[:, 0], one]; B = np.c_[T[:, 0], one, T[:, 2]]
fa, fb = fit(A), fit(B); pa, pb = loo(A), loo(B)
print(f"A  time = {fa[0]:.2f} x arithmetic + {fa[1]:.0f} us                         left-out error {np.abs(pa/us-1).mean()*100:.0f} % mean, {np.abs(pa/us-1).max()*100:.0f} % worst")
print(f"B  time = {fb[0]:.2f} x arithmetic + {fb[1]:.0f} us + {fb[2]:.1f} cycles per missed line   left-out error {np.abs(pb/us-1).mean()*100:.0f} % mean, {np.abs(pb/us-1).max()*100:.0f} % worst")
print(f"{'product':18}{'gx':>4}{'measured':>10}{'arith':>8}{'busy %':>8}{'A left out':>12}{'B left out':>12}")
for r, t, a, b in zip(R, T, pa, pb): print(f"{r[0]:18}{r[1]:4}{r[4]:10.1f}{t[0]:8.1f}{100*t[0]/r[4]:8.0f}{a:12.0f}{b:12.0f}")
