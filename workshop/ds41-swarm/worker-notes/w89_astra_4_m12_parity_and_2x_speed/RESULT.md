# M12 parity investigation and verify candidates

**Offline only.** No new silicon measurements or full-model token oracle. The M>6-only premise is contradicted by live logs. Do not revert the W88 selector fix to recover an older digest. No claim of 24–28 ms or 350–400 tok/s.

## What shifted

`../w89_live_hotswap_ab/server.err` lines 560, 563, 565 show M=6 arenas on all three ranks; its `client.log` has **27c82d9f70bf1c10** for REPEAT in all four configs. `../w88_live_m12_hotswap/client.log` has the same digest at M=12. `../w87_live_ab1` had **b90d4da56bb698d8** at M=6. The RAW and CODE logs also include wide batches. This is not a controlled width-only comparison. The subsequent `../w89_mega_v4_client.py` uses 27c82d9f70bf1c10 as the reference; this is not independent proof of scalar correctness.

The leading explanation is a **historical stale selector read**, already corrected in `6213e41` (`vj_ds41_verify_csa_attn_m.hiph`). At pos0=128, the first REPEAT verification uses Split-KV. With the default short index skip, the query indexer does not publish `sel`. Pre-W88 nevertheless read it. At cv <= n_sel the scalar TopK returns 0..cv-1, not repeated row zero. In a ratio-2 layer at row 2 (pos 130) cv=65. The old kernel can attend to row 0 65 times. The old M6 log advances 128→131; the M12 log 128→132. These positions alone do not prove which target logit changed. The loaded Split-KV hashes change from c9223eab… (W87) to 053189c4… (both new widths). WoA and other changes co-varied. The exact old VRAM contents and scalar 40L token trace are unavailable; attributing the full digest solely to this bug would require a controlled replay.

`python3 oracle.py` (see `oracle.log`) runs the production CSA CPU thread emulator and real scalar TopK with deterministic inputs, four splits, a wrapped 128-slot ring and zero-filled stale selections. Both revisions first pass with valid selections. Against sequential scalar attention, differing packed BF16 pairs:

|code|M6|M12|
|---|---:|---:|
|6213e41^ stale sel|1536/1536|3072/3072|
|current stale sel|0/1536|0/3072|

The stale test explicitly checks historical row 2. Current RoPE, ring, undo and causal reads also match. No new width-specific numerical fault was reproduced. The patch preserves the corrected semantics. To settle token parity, compare uncached greedy M1 vs M6/M12 on the identical pack and prompt, capture token IDs/top-two logits at 128–131 and repeat with short-index skipping disabled. Do not use throughput or a new golden string as the oracle.

## Performance changes

The supplied W88 M12 run has total wait but **no per-kernel M12 samples**: `core/vm_engine.cpp` only stamped M4/M6. The patch assigns M12 bits 4/5 in the existing uint8 mask, retaining one sample per regime and the capacity checks. W88 M6 rank0 stamped at pos 128 (`../w88_live_mri_stack/srv.err`): GU 5.701, DOWN 3.294, WoB+AR 3.003, WoA 2.101, split attention 1.980, router 1.924, dense W4A8 1.637 ms. These are prioritization data, not M12 deltas. 44.3 vs 26.0 is 1.70x time for 2x rows; 685 vs 633 packets includes 40 lost WoB/AR fusions and 12 extra gather packets. Row-dependent attention, projection, routing and collectives still scale. Exact +18.3 ms attribution requires the new stamps. At 9.14 tokens/step the **entire** step budget is 26.11 ms at 350 or 22.85 ms at 400.

* `vj_ds41_verify_pmc_gu12`: compact active tokens into panels of six, gate/up together. No tail LDS. Live W88 binary is W63 `rank6.hsaco` (exact SHA256 6381156f…); it is not the repo source. For 12 owners the CPU WG counter drops from 15,360 to 7,680 logical activation blocks and 162 to 82 barriers. Cost: >6 owners require a second pass over weights, so measure independently. 90 tasks per implementation, 28,160 FP32 projections and 1,165 Q8 blocks bit-exact vs scalar, including distant owners and duplicate slots. Corruption caught in each. GU shim adapted from W63 `check.cpp`; `oracle.py` extracts actual bodies. 
* `vj_ds41_verify_dense_v5_m12`: 16-block stage instead of 8, same octet order, guarded 8-block tail; K=5120 goes from 39 to 19 WG barriers. Retire low activation half before high W4A8 load. M7..12 × 3 codecs × K=256/1280/5120 against single-row replay; bitwise match and corruption check. Updated repo CPU test included.
* `vj_ds41_verify_woa_v3_m12`: four tokens per panel, one wave per token, three 1 KiB stripes. Halves weight passes and barriers vs the repo two-token LDS version at M12. The loaded W88 `eb7375f7…` object instead reports **zero LDS**, so this is not a claimed 2x improvement over live. W88-derived scalar vs panel emulation: 132/132 exact, 66/66 negative controls detected.
* Experimental head candidate exceeded the register cap; reverted, no failed ELF delivered. No DOWN or AR replacement. For coordinator timing use separate A/Bs, compare like widths/regimes, exclude stamped calls from throughput.

## Delivery and verification

`lane.patch` passed `git diff --check` and forward `git apply --check` against a clean export of repo HEAD `7fd95c8` in `tmp/check` before application there. The shared repo already had these changes staged externally by the time of final checks; reverse check passed there. Do **not** apply twice. Host edit passed clang++ syntax-only on lane base. Repo privacy audit passed. No edits to shared repo, no CMake build, no GPU access.

Rebuild: `bash compile.sh verify_pmc_gu12 verify_dense_v5_m12 verify_woa_v3_m12`. Gate: `python3 ../repo/tools/vj_strict_gate.py --max-vgpr 40 hsaco/*.hsaco` (also built with kernarg maps). `gate.log`, `build.log`, `SHA256SUMS`, `oracle.log`, `privacy.log`. Whole ELF `.text` from `readelf -SW`, not just per-symbol sizes:

|hsaco/ object|peak VGPR|LDS B|.text B|kernarg B|
|---|---:|---:|---:|---:|
|vj_ds41_verify_dense_v5_m12.hsaco|39|7712|11544|104|
|vj_ds41_verify_pmc_gu12.hsaco|37|10752|15052|192|
|vj_ds41_verify_woa_v3_m12.hsaco|40|12288|5312|56|

All seven entries pass; zero scratch/spills, FLAT and BFE64. CPU results cover the tested component operations, not the end-to-end output SHA or silicon latency.
