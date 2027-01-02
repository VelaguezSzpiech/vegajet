# Relay | Lossless router replay for raw M=1

**Decision:** benchmark BF16 vs Tile12 and Rank12 first, if later admitted. Rank12 wins on space among the random-access layouts, not proven speed. No GPU execution, no lease, no engine integration. Source reference: VegaJet 846b9c5b95e9d42178bef89997df4598768b4901. This is a fixed-shape research fixture; production dispatch must instead check geometry, representation, arithmetic and safety descriptors.

## Why these experiments

Search and database integer codecs motivate packing predictable batches and measuring the consumer, not merely the compressed file.[1][2] GPU SQL research likewise motivates processing directly on compact inputs.[5] Radio astronomy’s Bitshuffle inspired separating exponent planes; we did not adopt lossy rounding.[3] ZipNN motivates reversible weight packing.[4] Recent lossless weight research and MINE motivated checking the actual entropy of this Q8 checkpoint rather than assuming a BF16 result transfers.[7][9] These are adaptations, not reproductions or transfers of published speedups.

Research lookup log (arXiv identifiers by topic): SIMD/inverted lists 1209.2137, 1401.6399; radio data 1503.00638; GPU SQL 2506.10092; lossless model storage 2411.05239; Shannon bound 2606.15789; single-stream entropy coding 2611.09424. Primary sources below.

## Results and rebuild priority

|Weight layout|All 41 matrices, bytes|vs BF16|VGPR / code bytes|Disposition|
|---|---:|---:|---:|---|
|FP32|257,949,696|+100%|9 / 440|Reference|
|BF16|128,974,848|—|9 / 448|Strong simple control|
|Rank12|97,225,609|−24.62%|21 / 788|Smallest random-access payload|
|Tile12|101,004,169|−21.69%|19 / 672|Simpler contender|
|Plane11|102,807,847|−20.29%|24 / 836|More exceptions, secondary|
|Patch12|108,837,847|−15.61%|21 / 788|Bitmap overhead, secondary|
|Dict8|152,742,258|+18.43%|18 / 616|Reject as storage win|

Counts include actual encoded data, indices, exception streams and tables, not allocator padding or observed bus transactions. The pair-load variants use BF16 or Tile12 unchanged (12 / 500 and 20 / 912). All nine extracted from the compiled shared object, zero reported private bytes and register spills; this is not formal project gate acceptance. See final-build.log, bench.isa and bench.notes.

Each original FP32 router weight was exactly BF16-representable. Keep sign/mantissa byte and a four-bit exponent offset relative to the most populated 16-exponent interval. If any lane falls outside it, store the entire 64-weight tile in BF16. Only 7,579 tiles required fallback. Tile12 stores a 4-byte tagged offset per tile; Rank12 stores a base offset and padded mask per 48-tile row. Population count of preceding wide tiles gives the extra 32-byte increments. Index storage fell from 4,030,464 to 251,904 B. Compared with earlier FoldLab's 96,829,800-byte sequential estimate, Rank12 pays 395,809 B more but implements random access in shared C++/HIP source. It is not a second additive saving. Patch12 and Plane11 instead use exception masks and full BF16 outliers; Dict8 uses a 256-entry value table and a costly 76,142,450-byte exception stream.

**Scale:** 31,749,239 B less per full unsharded router sweep than BF16. At an illustrative 840 GB/s, that difference alone corresponds to 37.8 microseconds of streaming, before extra instructions, cache effects or contention. Neither a timing nor a prediction. Do not multiply by GPU count or add previous FP32/BF16 savings. Faster BF16 is entirely plausible.

## Numerical controls

* CPU inputs: Hy4 Flash two GGUF shards; four saved CPU runs p00–p03, 48 states each, layers 1–41. Actual ffn_norm, ffn_moe_logits, router biases and scale; no generated states. See fixture.py, relay.py and final/summary.json for paths, header hashes and ordered array digest. No whole-shard hash claim.
* core/vm_lower_hy4.cpp:177–178 and ops/kernels/vj_universal_vm.hip:123–159: fast non-small branch reads one column per lane then advances by 64. Not proof every live configuration selects that branch. Keep bias in router selection, not GEMV. CPU oracle uses vj_vm_router.hpp. All 7,872 ordered ID lists matched those derived from saved logits. Maximum absolute logit difference 3.34e-6; saved logits are not a bitwise oracle. Reassigning adjacent pairs to lanes changed 7,856 normalized weight records but zero ordered lists. Pair loading k and k+64 in order is different.
* Each of seven storage formats checked on all 64,487,424 weights via shared decoder. host_check.py separately extracts the lane body from bench.hip, compiles on CPU and applies host wave reduction to one state per prompt (flattened 0,63,127,191), every layer and row. 755,712 comparisons across nine variants, zero bit errors, one-bit corruption detected. This does not execute the GPU binary or test GPU shuffles. See host-check.log.
* entropy.py reads all 42 gate and 42 output tensors. Independent empirical symbol entropies for half-scale bit patterns and signed code bytes per tensor leave 6.89% and 7.47% ideal savings before indexes/decoder. Reject a 10% target for this zero-order approach only, not conditional compression.

## Reproduction

Use Linux, Python with NumPy (tested 2.5.4), g++, binutils and the pinned VegaJet source headers. Set DEV_PROJECTS or VJ_REPO, HY4_DIR and ACTS if defaults differ. VJ_ROCM selects the HIP toolchain (tested TheRock 7.12). Keep assertions enabled. Inputs and binaries are excluded from the archive. From the extracted folder:

```sh
set -eu
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
bash cpu.sh check
python3 entropy.py check
diff -qr final check
python3 replay.py --offline
python3 host_check.py > local-host.log
cmp local-host.log host-check.log
bash compile.sh
```

final/ contains ten probe logs and the JSON summary. final-cpu.log, confirm.log, final-preflight.log and host-check.log distinguish tests, replay preparation and host arithmetic. Rebuilds can differ by version; do not overwrite reference files. See compendium.md for both bins.

## GPU handoff — NOT RUN

replay.prepare() constructs the data in RAM. replay.run(prepared,candidate,prompt,supervisor,log) is an import-only one-device operator plug-in, not an unattended launcher. Four prompt indices 0–3 × candidates 2–8: Tile12, Patch12, Dict8, Plane11, paired BF16, paired Tile12, Rank12. Each experiment brackets the candidate with FP32, BF16, candidate, BF16, FP32. Per arm: one untimed scan and 48 timed scans of 41 resident matrices; one input vector at each launch. HIP events exclude upload/readback; logits are checked bitwise after each arm. JSONL records raw times, median, p95, digests and ratios or failures. Require both BF16 flanks and both FP32 flanks; no automatic promotion. These are isolated projection scans, not router top-k timing, TP communication, generation or tokens/s.

Live work still needs explicit owner authorization, approved supervisor adapter and project benchmark admission. No adapter is bundled. Supervisor must supply admitted(), approved_hash(sha), healthy() and cooldown(seconds), enforce continuous independent telemetry, interruption and drain. Use only the installed pinned coordinator plus project rig queue and all project gates, with one matching physical card and dense local device. No direct CLI. Require 75 C HBM stop, zero UE/DE, all guard/power policy and artifact checks. Check end status and drain separately. Native qualification requires separate engine integration, Tier 0–3 and cross-model parity. A compile pass is not live clearance.

## Sources

[1] https://arxiv.org/abs/1209.2137
[2] https://arxiv.org/abs/1401.6399
[3] https://arxiv.org/abs/1503.00638
[4] https://arxiv.org/abs/2411.05239
[5] https://arxiv.org/abs/2506.10092
[7] https://arxiv.org/abs/2606.15789
[9] https://arxiv.org/abs/2611.09424