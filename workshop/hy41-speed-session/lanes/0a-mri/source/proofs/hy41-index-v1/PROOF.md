# hy41-index-v1: exact best 511 pools with an int8 screen and FP32 rescoring (12 layers per token, contexts above 2048)
Plain FP32 scan of n keys: 512 bytes and 2048 MAC per key. n = 116,451 per card at 1M (striped): 60 MB = 71 us at 0.84 TB/s, 36 us arithmetic. DERIVED.
Screen: 144 bytes per key (128 int8, scale, |k - k8|, |k8|) and 512 dot4 + 48: 16.8 MB = 20 us, arithmetic 116,451 / 64 x 580 x 4 cycles / 240 SIMD / 1.725 GHz = 10 us. DERIVED.
## Why the choice stays exact
score = sum_h w_h relu(q_h.k). |relu(a) - relu(b)| <= |a - b| and q.k - q8.k8 = q.(k - k8) + (q - q8).k8, so by Cauchy-Schwarz
|score - screen| <= E = |k - k8| sum |w_h||q_h| + |k8| sum |w_h||q_h - q8_h|, plus a slack of 1e-5 (A |k8|) for FP32 rounding.
Let t be the 511th largest value of (screen - E). At least 511 pools score >= t, so a pool with screen + E < t cannot be among the best 511.
All others are rescored with the FP32 keys; the final choice only uses those scores, ties to the lower pool.
The threshold is taken from a histogram: bin() is monotone, so bin(screen + E) >= bin(t) keeps a superset.
Phases: query | screen + histogram | threshold | candidates | FP32 scores | choice. Seven meets of 0.8 us (ESTIMATE).
Forecast (ESTIMATE): 1M striped 20 + 2 + 6 + 4 = 32 us per layer against about 80 for the plain scan; 160k mirrored 7 + 12 = 19 us. x 12 layers. Refuted if any selection differs or the 1M case needs more than 45 us.

## Three cards (DERIVED, before the run)
Every card scans a third of the mirrored pools and the striped pools it holds: at 1M 87,382 tiles x 144 B = 12.6 MB (14.6 us at 862 GB/s) instead of 37.7 MB (43.8 us). It sends its best 511 (score, pool) in 8 KB, 1.2 us on the slow link.
The global best 511 is a subset of the union of the three lists (a pool outside its card's best 511 has 511 better ones), so the merge is exact; ties go to the lower pool on every card alike because all see the same cells.
Below position 2048 all pools are taken: scan_needed() is false, no scan, no merge, SparseKA.sel = 0.
Merge v1 131 us MEASURED. Forecast v2 (ESTIMATE): 24 KB of cells 2 us, three digit passes 4 us, dealing 2 us, start 2 us: 12 us. It runs beside q_b and k_b of the attention (sel_flag), so 12 layers cost nothing when scan + merge end before phase 2 there.

## Card n3 (12-25 00:3x)
Choice exact. Scan 63.7 us for 47,616 pools (limit 42: REFUTED), a third 48.7 us, merge 24 to 27 us with waiting for one launch (limit 20: REFUTED; v1 131).
