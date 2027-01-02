# W63 GU12 — offline results

Test `rank6.hsaco` first, `duo.hsaco` if pairs are frequent, `paired.hsaco` as the simultaneous gate/up control. Each is a complete replacement for `vj_ds41_verify_pmc_gu12.hsaco`, **not** a partial object. No GPU measurements or live swap; neither speedup nor silicon parity is established. VJ_ALLOW_GPU=0 throughout. No repo edits.

## What the sources actually do

This dispatch is routed **Q3** (12 B codes + paired metadata) and shared **Q4** (16 B + half scale), not Q2. Prep already groups repeated experts across all token positions. In `vj_ds41_verify_pmc_gu12.hiph::project`, `if (!base)` loads both weights once and holds them across the two six-token banks. The singleton also reads each weight once. The CPU harness checked **10,240 distinct code addresses and 10,240 loads** per 32-row task (2 projections × 32 × 160), including full 12-owner masks, in baseline and all candidates. This is logical reuse, not a count of physical HBM transactions: Q3 x4 reads overlap, metadata is shared by adjacent lanes, and caches matter. There is no second weight pass to eliminate.

M6 `rows` uses 6 pairs of partials, one activation bank, two 16-block loader halves, and two WG barriers per K stripe. M12 `project` has 10 register pairs plus two LDS pairs, stages both banks even if one is empty, and takes four barriers per stripe. For 4 row batches × 5 stripes this is 80 vs 40 internal barriers even for two owners. The singleton path avoids that cost. The installed GU6/GU12 ELFs show 37/47 VGPR, 9216/14848 B LDS, 0/8 vector MUL32, and 2.46/2.00 static x4 per VM wait. The eight are static instruction sites, not eight cycles or a diagnosis of measured stalls. Prep12 had one more. M12 also has a different group count, ordering and task tail. These are plausible contributors, not a measured attribution of the reported 1.30× per-token gap. Need owner-popcount histograms, actual task times and stall counters to separate them.

**Occupancy correction:** 256 threads = 4 wave64s. With 64 KiB LDS, baseline fits only floor(65536/14848)=4 groups or 16 waves/CU, not the VGPR-only 20. GU6 and rank6 can fit 6 groups or 24 waves/CU by LDS and VGPR; paired and duo still fit 4. These are ceilings, not achieved occupancy.

### Why not repeat W61

`../w61_astra_pmc_gu12/project.inc` kept weights across owners but looped over projections separately. Bank and fused general paths restaged activations twice, with up to 2 × 4 × 5 × 3 × 2 = 240 internal barriers versus 80. Fused's two-owner exception read activations directly per row; stream's general path also replaced inter-row LDS sharing with independent per-row activation loads for both projections (16× logical block reads vs baseline for a full group, not necessarily 16× HBM). W61 static x4/wait was 1.67 fused, 1.58 bank, 1.63 stream versus 2.00 baseline; x4 instructions remained but burst density fell. Consistent with supplied 199.3/194.3/188.4 vs 201.1 tok/s; not proof of stall causes.

## Changes and evidence

| GU12 | VGPR | SGPR | LDS bytes | whole ELF .text bytes | x4/wait |
|---|---:|---:|---:|---:|---:|
| rank6 | 36 | 85 | 10752 | 20972 | 1.93 |
| paired | 39 | 91 | 16384 | 19784 | 1.33 |
| duo | 38 | 86 | 15872 | 22472 | 2.06 |

All three retain the baseline singleton schedule. Address products use exact bounded u24 operands (row <768, stride ≤2880, block <160, owner <12, output slot index <84); prep derives token/block from the uniform 8-block WG number instead of dividing a vector index by 160. Quantization, permutations, grouping, five FMA steps per lane, XOR reduction order, duplicate slot writes, shared zeroing and store drains are retained.

* **A — rank6:** pack the set bits into a uniform 24-bit token map for 2–6 owners, even for distant positions like 0 and 11. One fill, both projections, six register pairs, no LDS partials. Only >6 owners (including shared) use 0–5 then 6–11 with the exact same weight registers. Two waves handle gate, two handle up concurrently, sharing the fill. This halves rows per tile to four for dense groups, so activation fills and barriers double there. No serial projection loop.
* **B — paired:** direct baseline derivative. Keep eight rows, both weights and projections together, same K loop, same activation volume. Four-owner banks skip empty masks, eight pairs in registers and four in lane-private LDS, separate loader halves for lo/ss and hi. Undo nibble XOR once outside the owner dots. This trades more LDS partials and a third potential bank for 39 VGPR. The first 43-register draft was rejected (`rejected43.log`). The final 16 KiB is exactly the requested ceiling. Weakest burst density; not an occupancy win.
* **C — duo:** for any pair cache both complete 160-block vectors once in LDS, one fill barrier and no K barriers. Both projections use the same staged vectors across all four row batches. Unlike W61 fused, no pair activation loads per row. Other multi-owner routes use rank6 with pre-unbiased weights. The larger LDS allocation applies even to non-pair tasks.

CPU workgroup counts per task including two common barriers (`check.log`); entries are Q8 block reads / WG barriers:

| M12 mask | baseline | rank6 | paired | duo |
|---|---:|---:|---:|---:|
| 001 | 160/3 | 160/3 | 160/3 | 160/3 |
| 801 | 1280/82 | 1280/42 | 1280/82 | 320/3 |
| 003 | 1280/82 | 1280/42 | 1280/42 | 320/3 |
| aaa | 3840/82 | 3840/42 | 3840/122 | 3840/42 |
| fff | 7680/82 | 15360/162 | 7680/122 | 15360/162 |

All three diagnostic audits flag low x4/wait; the hard gates pass. Static ratios include mutually exclusive paths. Dense-heavy traffic could regress on all three. At 40 calls, saving 3–6 ms requires **257.2–182.2 µs/call** versus 332.2. At fixed accepted tokens, if 13.288 ms really is 25% of step time, 201.1 tok/s becomes ~213–227 tok/s from those savings; 245 would require ~9.5 ms. Benchmark kernel latency separately from acceptance.

## Reproduction and limits

From this directory: `VJ_ALLOW_GPU=0 bash build.sh rank6 paired duo` then `VJ_ALLOW_GPU=0 python3 check.py` and `sha256sum -c SHA256SUMS`. The build takes slot 0, generates self-contained candidate bodies against repo headers, runs the requested `fast_lab/compile_hsaco.sh ... --max-vgpr 40 -- -DVJ_VERIFY_PMC -mllvm -disable-machine-licm`, then strict-gates again with `abi.map` and the LDS ceiling. See `build.log`, individual logs and `.isa`. Both entry points in each ELF have zero scratch, spills, AS0 flat, MUL32 and s_bfe_i64. Prep is 13 VGPR/65 SGPR/3232 B. Both `vj_verify_pmc_prep12` and `vj_verify_pmc_gu12` match installed ELF argument metadata (192 B by-value, hidden block at 192, segment 448, wave64). Repo privacy audit passed (`privacy.log`).

`check.py` extracts actual GU bodies and dot helpers; `check.cpp` simulates 256 lanes and barriers against independent scalar Q3/Q4 decoding. Baseline and **each** candidate passed 90 tasks M=7–12, 28,160 bitwise FP32 projections and 1,165 Q8 slot blocks (codes, sums, scale bits), repeated slots, shared masks, nonzero expert offsets, and deliberate corruption detection. Prep indexing equivalence checked over 1,920 blocks; harness constructs scratch via host helpers, not device execution of prep. CPU tests are finite, not proof for every input or GPU ISA, synchronization, token parity or throughput. Live validation is left to the coordinator.
