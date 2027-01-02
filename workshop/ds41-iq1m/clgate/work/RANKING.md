# Ranking of open ideas (clgate, rank.py; path: gate/math_engine/catalogs/critpath, build 8e886b4b)
Saved ms per step, middle (range). ESTIMATE throughout unless the basis says WHOLE STEP. Order: probability x mean of the four cases.
Not additive: after one block shrinks, another path takes over; "[quote removed]" (1 to 6 ms) has no owner in the trace.

| # | idea | P | lead | 1 row @16 | 6 rows @16 | 1 row @1200 | 6 rows @1200 | prob |
|--:|---|---|---|---|---|---|---|--:|
| 1 | lut-iq1s | P2 | clunlock | 0.32 (0.16..0.40) | 3.56 (1.78..4.49) | 0.32 (0.16..0.41) | 3.88 (1.94..4.89) | 0.75 |
| 2 | dense-inplace | P1 | clkern | 0.10 (0.00..0.25) | 1.33 (0.80..1.50) | 0.10 (0.00..0.25) | 1.33 (0.80..1.50) | 0.90 |
| 3 | head-parallel | P4 | clkern | 0.41 (0.29..0.54) | 1.12 (0.81..1.50) | 0.41 (0.29..0.54) | 1.12 (0.81..1.50) | 0.80 |
| 4 | csa-chain+rawsel | P5 | clkern | 0.18 (0.00..0.25) | 0.34 (0.00..0.45) | 0.45 (0.20..0.70) | 0.25 (0.00..0.45) | 0.90 |
| 5 | state-fuse | P3 | clstate | 0.45 (0.20..1.00) | 0.45 (0.20..1.00) | 0.45 (0.20..1.00) | 0.45 (0.20..1.00) | 0.60 |
| 6 | router-r1 | P4 | clstep | 0.46 (0.00..0.46) | 0.36 (0.00..0.54) | 0.48 (0.00..0.67) | 0.36 (0.00..0.54) | 0.50 |
| 7 | lut-q1 | P2 | clunlock | 0.00 (0.00..0.00) | 0.65 (0.33..0.82) | 0.00 (0.00..0.00) | 0.64 (0.32..0.81) | 0.60 |
| 8 | q1-row1-m6 | P2 | clunlock | 0.00 (0.00..0.00) | 0.53 (0.26..0.67) | 0.00 (0.00..0.00) | 0.53 (0.26..0.67) | 0.70 |
| 9 | task-copy-flag | P4 | clstep | 0.36 (0.16..0.48) | 0.36 (0.16..0.48) | 0.36 (0.16..0.48) | 0.36 (0.16..0.48) | 0.50 |
| 10 | hybrid-iq1s | P2 | clunlock | 0.00 (0.00..0.00) | 0.19 (0.09..0.24) | 0.00 (0.00..0.00) | 0.22 (0.11..0.27) | 0.70 |
| 11 | bfp24 | P2 | clunlock | 0.00 (0.00..0.00) | 0.85 (0.00..1.54) | 0.00 (0.00..0.00) | 0.85 (0.00..1.54) | 0.15 |
| 12 | csa-picks | P5 | clkern | 0.26 (0.00..0.48) | 0.00 (0.00..0.00) | 0.26 (0.00..0.48) | 0.00 (0.00..0.00) | 0.45 |
| 13 | q1m6z | P2 | clunlock | 0.00 (0.00..0.00) | 0.17 (0.00..0.30) | 0.00 (0.00..0.00) | 0.17 (0.00..0.30) | 0.30 |
| 14 | dense-planar | P1 | clkern | 0.16 (0.00..0.32) | 0.00 (0.00..0.00) | 0.16 (0.00..0.32) | 0.00 (0.00..0.00) | 0.25 |
| 15 | q1-row1 | P2 | clunlock | 0.00 (-0.10..0.15) | 0.00 (0.00..0.00) | 0.00 (-0.10..0.15) | 0.00 (0.00..0.00) | 0.35 |

## Details
- **lut-iq1s**: column-split sum tables, IQ1_S gate/up + Down (b3a94c30, VJ_IQ_PLANAR). Basis: card probe, synthetic weights. Missing: whole step, exact check, planar load path for card and RAM experts, proof. Excludes: hybrid-iq1s, bfp24.
- **dense-inplace**: attn: in-place dense layout (22197b16). Basis: WHOLE STEP at pos 16 (3 reps), exact pos16 PASS. Missing: 41-rep A/B, pos 1200 exact, block in proof. Excludes: dense-planar (other weight layout).
- **head-parallel**: head: copy the three logits at once + one-row head kernel (0fd95254). Basis: timeline + forecast. Missing: card run (whole step, exact). Excludes: -.
- **csa-chain+rawsel**: csa: chain after site + no union at long context (ca752275, 975195e0). Basis: WHOLE STEP measured. Missing: alternating A/B at 1200, block in proofs. Excludes: -.
- **state-fuse**: fuse post_y, hc_mix, prepare, bf16 into fewer launches (text in DIAGNOSIS only). Basis: ESTIMATE: about 100 launches x 4.7 us; kernel time itself not priced. Missing: kernel prototype; ask for card time only after CPU proof. Excludes: router-r1 (bf16 part).
- **router-r1**: flow: router to card 1 + fused one-row router (1bda105c). Basis: forecast; six-row figure is my ESTIMATE. Missing: parity probe after the fix, A/B. Excludes: clstate fusing bf16.
- **lut-q1**: sum tables for Q1_0 gate/up, six rows (one row: no gain). Basis: card probe. Missing: wiring (handed to experts), planar Q1_0 layout, proof. Excludes: q1m6z; q1-row1-m6 on the 4 Q1_0/Q1_0 layers.
- **q1-row1-m6**: experts: one row1 launch for the 4 Q1_0/Q1_0 layers at six rows (b2c6e262). Basis: card probe. Missing: whole step m=6, exact check. Excludes: lut-q1 on those 4 layers.
- **task-copy-flag**: clunlock task: task-table copy without barrier, last copy fused with the flag. Basis: forecast 0.3-0.5 ms (DERIVED). Missing: code, proof. Excludes: overlaps head-parallel on the same host/copy entries.
- **hybrid-iq1s**: experts: single-row experts to the one-row kernel (32ff6974). Basis: card probe. Missing: whole step m=6. Excludes: lut-iq1s, bfp24.
- **bfp24**: xdown: BFP24 digits with v_dot4 (in progress). Basis: forecast only x0.55, ESTIMATE. Missing: kernels, probe, accuracy check. Excludes: lut-iq1s, hybrid-iq1s.
- **csa-picks**: csa: preload pick indices (csa-m1-picks, uncommitted proof). Basis: forecast only x0.55; its time is hidden in "parallel launch". Missing: probe (queued), commit. Excludes: -.
- **q1m6z**: experts: Q1_0 token rows in the grid (prototype, not in src). Basis: forecast only x0.55. Missing: its probe (q1_rowz1), source, proof. Excludes: lut-q1.
- **dense-planar**: clunlock: planar Q5_K one row, q_b only (slower for the other products). Basis: probe in another harness. Missing: engine-equal probe, wiring, proof. Excludes: dense-inplace.
- **q1-row1**: experts: one-row Q1_0 gate/up (b2c6e262). Basis: 6.2 us warm / 11.5 cold per layer: under 10 us, no probe credit. Missing: whole step (step34m1 queued). Excludes: lut-q1 one row.

## Not priced
- clstep VJ_FLOW_OPT bit 0 (no fences without barrier): no magnitude; at most the hc_mix_m6 time on the path (738 / 2205 / 934 / 2309 us). Run op16 queued.
- clstep VJ_CODE_VRAM=1: no magnitude; candidates prepare_m6 and post_y_m6 (1449 / 2629 / 1955 / 2733 us). Run queued.
- attn C4 (8d7adb65): changes M=4 only, nothing in the four cases.
- xdown v_dot4 Q8: changes results; needs the owner. Not ranked.
- clkern wide groups (work/wide): diagnostic arms, no proposal; 512-lane Q5_K already refuted (1af8e640).

## One compatible set (dense-inplace, lut-iq1s, lut-q1, head-parallel, csa-chain+rawsel, state-fuse)
Plain sum of the middles, an upper figure: 1 rows @16: 13.75 -> 12.30 ms, 6 rows @16: 36.90 -> 29.44 ms, 1 rows @1200: 17.09 -> 15.36 ms, 6 rows @1200: 43.21 -> 35.53 ms
