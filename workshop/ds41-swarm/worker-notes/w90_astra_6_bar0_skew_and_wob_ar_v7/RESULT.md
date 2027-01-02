# wo_b AR v7 schedule — v6 ABI drop-in

Offline candidate, **not a measured speedup**. No GPU execution, no timing or end-to-end token parity claim. `lane.patch` passed `git apply --check` against the repo and a clean archive of HEAD `92b74550a7cc39627eddacea23e93b45761e7b3a`. The archive was patched and the oracle rerun there. Existing V6 selection, symbols, kernargs (232 B, epoch at 120), 40 × 1024 geometry, 24/16/24 partition and peer order are unchanged. Object: `hsaco/vj_ds41_verify_wob_ar_v6.hsaco`.

## Why the times differ

Same wire size isn't same work. Combine sums seven FP32 planes; wo_b computes a dense W4A4 projection first. K=3072 ranks stream 5120 × 96 × 18 = 8,847,360 weight/scale bytes each vs 5,898,240 at K=2048. Only 40 WGs cover the projection, so at most 40 CUs can work on it. Earlier arrivals also pay for slower ranks at the collective. Aggregate wall times cannot isolate attention skew, projection stalls and BAR0 waits. V6 only accepts W4A4; W4A8 paths are untouched.

V6 **already** uses LDS for push and fuses HC post through `finish_opt_t<false>`. The FP32 partial mirror isn't reloaded by AR. `vj_verify_pmc_hc6` is defined in `ops/kernels/vj_ds41_verify_hc_collapse_v2.hip`, not a separate pmc_hc6 file. It checks all tile verdicts and reduces across HC planes and tiles. A tile-local dot would change the strided FMA chain, and independent WGs cannot assume all HC stores are visible. No HC6 fusion or credit for its time.

## Changes and evidence

- Stage up to three complete slices together, then reuse LDS for the output after a barrier. Through the point where push can start, WG barriers fall from 6 to 3 at K=3072 and 4 to 3 at K=2048. Larger supported K uses multiple batches.
- Unroll four weight blocks per slice, issue three x4/scale pairs, consume one then issue the fourth. Both ISA bodies show partial waits `vmcnt(4), vmcnt(4), vmcnt(2)` before the final drain. Same ascending block order, DOT8, scale, FMA and octet reductions.
- Push lanes issue three non-temporal x4 peer stores before two aligned x4 FP32 mirror stores using the same LDS values. The last wave stages HC mix concurrently. No extra publication, no cross-WG wait, no change to release/acquire, timeout, sticky abort or reduction code. This overlaps work within each tile, not a split-tile protocol.

## Offline checks

`bash build.sh` uses the lane hipcc wrapper, `--genco --offload-arch=gfx906 -O3 -fuse-cuid=none`, then unbundles. `python3 ../repo/tools/vj_strict_gate.py --max-vgpr 40 hsaco/*.hsaco` PASS; also passed with `--max-lds 12288 --no-atomics --kernarg-map ops/kernels/vj_ds41_verify_wob_ar_v6.kernargs`.

| entry | VGPR | SGPR | LDS B | text B | scratch / spills / FLAT / BFE64 |
|---|---:|---:|---:|---:|---|
| m4 | 37 | 45 | 8052 | 5740 | 0 / 0 / 0 / 0 |
| m6 | 39 | 47 | 12052 | 6432 | 0 / 0 / 0 / 0 |

Whole ELF `.text` 0x3020 = 12320 bytes. Both hidden_block_count_x offsets 232. See `isa.log`, `notes.log`. Privacy audit passed working tree only (shallow history).

```
clang++ -std=c++20 -O2 -ffp-contract=off -I. tests/test_ds41_verify_wob_ar_v7_cpu.cpp -o oracle && ./oracle
```

PASS M=2–6. CPU emulation replays V6's full-slice dense_v5 product and original push vs the new shared stage/product and mirrored push. Byte comparisons cover lane accumulators, FP32 partials, three peer banks and HC results for all 40 tiles, both banks, and full rank K values. Additional single-tile cases cover remaining supported K sizes. Flipping rank 1's FP16 sign bit changed HC in every negative control. The common epilogue is replayed, not an independent hardware coherence test. Live per-rank A/B and token parity remain necessary to evaluate the 1–1.5 ms goal.

SHA256 object `59296f288db6cad3c4c26ab6003ea8fa8d6c638738d95e7e1c4c37e823bfad87`; patch `f266b6dca529bbfc101ba017a8f5434f4dbefd1feb6e8db3db10a3a3cae751ee`.
