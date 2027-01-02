# Sparse score and attention release audit

This CPU-only audit covers commit dd94e7e2, the pending score and attention release, the `focus` benchmark and the reservation owner's `sparse7.log`. I used the recorded three-card and Card 0 evidence. No hardware commands or release-file edits were made by the audit.

## Source and dispatch

* Packed scores use 128 threads. Coarse dispatch is one group per active run and 64 anchors per Y group. Fine dispatch is one group per query and 128 expanded keys per Y group. Both have a 216-byte explicit kernel argument. Row metadata packs a 20-bit position below a lane number. The production lane-table builder checks consecutive ascending query positions within each run and rejects a repeated lane in disjoint runs. The packed path requires a lane step, matching nonempty row table, at most 30 rows, stacked mode, top-k 2048 and runs of length 1–3. Earlier decoding conditions also require all lane positions at least 65536. The regular kernel handles other shapes.
* The coarse score can load the last valid key of a run for all queries in that run. It stores negative infinity individually for each query where the key is in the future. A key after the last query is read from the valid dummy row at position 0 and still masked. Fine scoring recomputes the test for the individual query. Coarse scores occupy 32768 columns per query. Their 2048 chosen block IDs live beyond this region. Fine writes occupy 16384 columns, leaving IDs intact for the remap. A 250880-row pitch puts every physical row index below 2^24, and even the last packed byte offset fits 32 bits.
* Signed nibbles move to the high half of each byte. Their apparent signed value is exactly 16 times the original. Matching even and odd query bytes are permuted into the same order. Four 128-element dot products have magnitude bounded by 2,097,152 before the exact arithmetic shift. The four head scales, clipping and fused weighted accumulation retain the original arithmetic. The selector still uses full physical rows and source-order tie breaking. CPU replay of the captured M15/20/30 scores passed signed products, causal masks and independent top-2048 selection.
* The existing stacked mode computes a selection on each even ordinal attention block, then uses those query-specific indices for the next attention block. Intervening GDP layers leave that selection intact. No additional cross-layer or temporal reuse was introduced. A multi-lane step first resets rank pointers to lane 0. Query-specific offsets use the row's lane and its full 250880-row stride. Draft attention instead uses the pre-existing ring and recent-row selection.
* The 232-byte full-chunk kernel uses 256 threads and M × 16 groups with zero dynamic LDS. It requires a non-draft, unpaired lane step, 2048 selected keys, 16 chunks, M in [9,30], five or six local heads and every position at least 2048. For position 2047, exactly 2048 keys are visible and the old dense path remains active. Early or mixed prefixes, shorter tails, paired runs, changed top-k and MTP keep the general kernel with 24,576 bytes dynamic LDS. Query staging and output partials share LDS only after block-wide barriers. All 128 keys participate in the original two 64-key sums and four-wave value reduction. The fifth-head case skips the unused sixth output.
* The geometry test extracted the release's actual host row builder, row decoder and emulated integer operations. All 1,048,575 nonempty ten-lane masks passed, covering 15,728,640 query rows and 7,864,320 runs, plus 4096 shifted dot pairs. Two malformed run cases were rejected. The separate attention replay in `../../attbench/AUDIT.md` checked 7,432,744,704 output bytes across the seven candidates and controls.

## Physical prefill cap

The release fixes `kMaxChunk` and `kCacheChunk` at 32. In `tools/m5n/vj_m5n_engine.cpp`, `check_chunk` rejects sizes above 32. Both server and resident checks require exactly 32. The request parser in `m5n_serve.hpp` rejects a chunk field. The cache and interleaved path use the same chunk size. `core/m5n_spec.hpp` emits at most the lesser of the chunk and remaining prompt length. For this host, `e.cap` is the maximum of 32, the speculative depth plus one and 30 lane rows, hence 32. The `forward` entry rejects any larger row count before dispatch. The standalone parser test rejected seven override attempts. All 324 CPU prompt plans passed, spanning 9,417,550 simulated launches. Each interleaved slice was one chunk.

## Numerical and performance evidence

The wave uses two complete sweeps in reverse order within each format. The per-lane timed token count excludes the prompt's first output token. All 16 policy 5 cohorts produced 10 × 256 positions each, and every position matched the earlier same-format control. The table shows medians across the two repetitions, plus the means of two 32-step wall measurements without profiling. The component deltas compare with each format's control in the same load.

| Side | Format | Change | Median | Slowest | Visible | Tokens/round | Wall M20 / M30 ms | Saving M20 / M30 ms |
|---|---|---|---:|---:|---:|---:|---|---|
| 0 | Q8 | Control | 84.2260 | 83.3331 | 14.0285 | 1.5357 | 17.724770 / 24.188160 | – |
| 4 | Q8 | Chunk | 87.4776 | 85.7386 | 14.6296 | 1.5455 | 16.969160 / 23.143075 | 0.755610 / 1.045085 |
| 5 | Q8 | Scores | 87.1472 | 85.3718 | 14.5770 | 1.5427 | 17.154935 / 23.285530 | 0.569835 / 0.902630 |
| 1 | Q8 | Both | 89.4307 | 87.7703 | 14.9060 | 1.5451 | 16.405975 / 22.275905 | 1.318795 / 1.912255 |
| 2 | INT8 | Control | 88.4208 | 87.1035 | 15.9811 | 1.5464 | 16.744220 / 22.614155 | – |
| 6 | INT8 | Chunk | 90.9012 | 89.4254 | 16.4339 | 1.5394 | 15.991435 / 21.587700 | 0.752785 / 1.026455 |
| 7 | INT8 | Scores | 90.5349 | 88.6044 | 16.3763 | 1.5320 | 16.178330 / 21.740535 | 0.565890 / 0.873620 |
| 3 | INT8 | Both | 93.1016 | 92.2484 | 16.8098 | 1.5473 | 15.454175 / 20.705105 | 1.290045 / 1.909050 |

The two complete 640-position teacher traces were byte-identical to their prior controls. Widths 1, 2 and 3 had zero cross-width differences. Float64 recomputation against the stock trace gave Q8 638/640 top-1 and mean KL 0.000800194202, INT8 634/640 and mean KL 0.001746869479. All 20 recall token streams matched their earlier controls. Each had all three expected visible strings, 366 generated tokens in Q8 and 560 in INT8.

At 250K, K=1 yielded 89.2665/88.0608/14.9150 Q8 and 92.6394/90.8111/16.7391 INT8. K=2 policy 0 yielded 88.7602/86.0343/14.8850 Q8 and 92.3400/90.2360/16.7041 INT8. Policy 5 leads the two-run INT8 median and slowest-chat rates and the Q8 median. K=1 has a small Q8 slowest-chat advantage of 0.29 tok/s. One INT8 policy 0 repetition at each depth differed from its same-format baseline only on the batch tail. The first changed position was 252 at K=1 and 248 at K=2, with each comparison crossing the existing M9 exchange cutoff.

## Wave completion and binary identity

The full log contains 34 ten-lane speed cohorts and two recall cohorts. I independently checked 5793 rounds, 56,363 lane-round records, accepted counts, K histograms, 32-row chunks, checkpoints and per-lane decode times. The worst elapsed difference from the rounded log was 0.000498 ms. Each of the 8 arms, 2 widths and 3 ranks showed the expected score, selector and attention symbols and 96 launches of each category over 12 profiled steps. The regular and packed score kernels each execute two passes in four selected blocks per step. The attention kernel runs in all eight blocks. The probes showed 0/0 Q8 oracle differences for all Q8 arms and the same 9/18 differences against Q8 for all INT8 arms. All 36 engine thermal reports were zero pause. The 3372 telemetry samples peaked at 28.38142 GiB per card and 78/68 °C junction/HBM. The 175 W and 1140 MHz monitor, which checks UE/DE on every sample, completed, and the engine reported zero release errors.

All ten shorter-context arms matched their earlier Q8 outputs. At 143479 prompt tokens K=2 policy 5 measured 87.7026 / 87.0358 / 28.3085. At 8183 it measured 86.1220 / 84.9585 / 0. The final profiles and quality checks are for this benchmark load. The live multi-turn server gate remains separate.

Independent clean CPU builds reproduced all four modules and all three host binaries byte-for-byte. The 121 files in the measured module directory equal the previous 118 plus the three candidates. The 116 Q8 modules and 118 INT8 modules equal their respective prior release banks plus those candidates, including the renamed measured expert modules. Every entry in both new and both old manifests matched. Each production build recorded 19 successful poll checks.

| Artifact | SHA-256 |
|---|---|
| Packed coarse | 30c1ca245d94e927a1d0e7f821d05c5ea7b45f2114b131e183c6c91b3394edd3 |
| Packed fine | 67dc984c7c9f67d841c1f2bcf8be00c2fcd294db7f7732de2a39cae771e7d70d |
| Full chunk | 64b6549ee41eee101285c6ccf5ed7ef9e94496f70c4402079226f6fae7aaf466 |
| Stacked selector | 90a364487e4071e2ed0ea71930db9726077112f6261bcda2b82ec25197367009 |
| focus | 0154dfac7841a09631c9e7ff64c1ec8a5e13e2bf8abc1263762a524433b3200c |
| n32sparse host | 85eda50e4d4d5cf1a8c9496b0cb456f3a6e122672356aefd4faa0ae928a4d282 |
| n32sparse-i8 host | bb5d6d78cb8baf67d2d794d3bd5abb1dc42333aba5f1f5b03374be613777c502 |

## Findings

**PASS** with 0 P0 and 0 P1. Both optimizations clear the 0.5 ms whole-step threshold separately and combined. One P2 performance disclosure applies. The full-chunk compiler requested six waves per execution unit and reports achieved occupancy of four. Its strict gate passes with 41 VGPR, 15,408 bytes static LDS and zero scratch. The gate's register-only wave label does not predict actual occupancy. Coarse, fine and selector also passed with 35, 48 and 42 VGPR and zero scratch.

The CPU evidence is in `binary.log`, `compile.log`, `geometry.log`, `score-cpu.log`, `prefill.log`, `kl.log` and `wave.log`. The source and measured logs are fingerprinted in `inputs.sha256`.

