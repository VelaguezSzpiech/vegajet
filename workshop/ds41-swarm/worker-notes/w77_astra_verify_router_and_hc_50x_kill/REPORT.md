# gfx906 VERIFY_MRI — offline candidates, not a measured speedup

**Deploy the router HSACO and host patch together.** The 112-byte ABI is unchanged but the old grid is incompatible. The other three objects keep their grids and argument layouts. Do not mix the router host/object revisions: a mismatched grid returns without publishing results. Refresh the loaded function metadata (notably LDS reservations), cached plans and object hashes. No shared repository modifications or GPU execution.

## Findings and projected impact

The supplied 40-layer M=6 timings total 7.786 ms. **1.5 ms is not demonstrated or predicted here.** At the stated Q8 weight-only floor of 0.117 ms, the remaining 164 launches would have to average 8.43 µs including their serial tails. The HBM ratio is not a speedup estimate. No counters or timeline were provided to apportion the 98.2 µs.

For planning only: if router and RMS each halve in duration, Q8 improves 1.5× and HC stays flat, the five totals become 1.965 + 1.394 + 1.176 + 0.347 + 0.395 = **5.277 ms**, saving **2.509 ms** (30.752 → 28.243 ms if fully additive). These are explicit sensitivity assumptions, not calibrated performance estimates. HC could regress with more LDS; router could lose time to counter contention. Even making the router free leaves 3.856 ms. Compare each object separately on identical inputs before adopting.

### Why the router is not a 55.7 MB copy

`ops/kernels/vj_ds41_verify_macro_router.hip` defines `VJ_VERIFY_M12` even for M=6, then includes `vj_ds41_verify_router_onepass.hip`. The live macro is **not** the narrow four-wave-per-row implementation. Originally 34 WGs cover 136 experts on a 60-CU MI50. Each of 136 waves does ten K iterations; each loads its BF16 vector **once** but serially visits six tokens with runtime guards and scheduling barriers in a 12-slot expansion. One lane performs 480 ordered FMAs plus six reductions. Besides 1.393 MB of weights per layer, the waves request 16.71 MB of FP32 X data (mostly reusable, not necessarily HBM). Then the kernel also packs two GU Q8 layouts, publishes logits through an agent fence/arrival counter, and leaves one WG to run six nonlinear Top-6 selections in two rounds and build the compact expert schedule. Neither a 6× redundant BF16 stream nor a specific bank conflict is supported by this source.

Now each WG cooperatively loads one 10 KiB row into LDS once; four Wave64s split tokens as w,w+4,... . The longest M6 lane chain is two tokens (160 FMAs), with two K chunks unrolled, the original 8-wide FMA order and descending XOR tree. 136 WGs instead of 34 spread work across more CUs and allow packing all 960 activation blocks in one grid stride. Top-6 shifts only occupied 64-expert chunks into six registers of keys (three chunks at E=136); the original DPP sort, tie key, normalization and GU schedule remain. Tradeoff: one more barrier, extra LDS reads, 136 instead of 34 counter arrivals. The last-WG tail is still serial across the grid.

### Other kernels

* `vj_ds41_verify_hc_collapse_v2.hip` with `VJ_VERIFY_PMC` includes `vj_ds41_verify_hc_split_m.hip`. Each call includes 24×20480 FP32 projections per token, square reduction, a last-arriver **20-iteration Sinkhorn** with dependent divisions, plus optional collapse/RMS/quantization. The dot path requests ~17.7 MB across M=6 before cache reuse. Paired dots and optional squares now publish half-wave partials together, replacing 2–3 reduction barriers with one. Same ordered8 fold, arrival protocol, Sinkhorn and quantizer. Looping collapse/emit with five LDS vectors per lane reduces instruction footprint; static pre6 barriers 6→4. 20,592 B limits residency to three WGs/CU, enough in aggregate for 78 WGs but not evidence of faster execution. The shared PMC source also builds and gates at M12 (not packaged).
* `vj_ds41_verify_micro_batch.hip` → `vj_ds41_rms_quant.hip`: each of four waves still computes the reference 64-lane norm, preserving exact accumulation. Baseline ISA has one input load then vmcnt(0) per sum iteration; the new bulk loop issues eight independent loads before the first wait and accumulates in order, with a scalar tail. Output/quantization unchanged. Tiny grid remains a limitation.
* `vj_dspark_straight.hip`: Q8Wave64 used four overlapping uint4 requests for each 16-byte vector then selected a word. New code loads one contiguous dword/lane, with a separate full-M6 path to hoist token predicates. No 4× HBM claim: coalescing matters. Same split weight/half-scale planes, signed dot4, scale multiplication, FMA, 60 K iterations and Wave64 reduction. ISA no longer has the overlapping x4 weight instruction. Six rows of activation words and scales still cost substantial cache bandwidth.

## Dispatch and resources

Grids in **WGs**; all use 256 workitems/WG. Host `grid_x` is WGs × 256. Baselines copied from `../repo/build-gpu/hsaco`, not authenticated as the exact timed binaries. Bytes below are per-symbol gate TEXT, not entire ELF sizes.

Router and HC hidden_block_count_x offsets match the host sizes. Micro RMS and Q8 have no hidden block-count argument; their ELF by-value and segment sizes equal the host sizes.

|symbol|host bytes|WG grid old → new|VGPR old → new|LDS bytes old → new|TEXT bytes old → new|
|---|---:|---|---|---|---|
|vj_verify_macro_router|112|34×1 → 136×1|48→40|2352→12592|19976→11392|
|vj_verify_pmc_pre6|152|13×6 unchanged|36→39|8304→20592|13936→5940|
|vj_verify_pmc_hc6|152|13×6 unchanged|41→40|8304→20592|14260→6216|
|vj_ds41_micro_rms|160|1 or 2 ×6 unchanged|24→24|0→0|1692→1912|
|vj_dspark_tile_q8_wave|176|1280×1 unchanged|44→32|0→0|3068→4912|

* `core/ds41_dispatch_hot.cpp:471–565` sets the original onepass args (X, BF16 W, logits, bias, IDs, weights, k_eff, count, shapes and scales). `core/vm_engine.cpp:22021` calls `core/ds41_verify_macro.hpp::fold_gu`, which adds scratch/reserved and now replaces the grid only on successful macro folding. The nonmacro grids stay untouched. Benchmark caller updated in `tools/vj_bench_verify_macro_fuse.cpp`.
* `core/ds41_dispatch_hot.cpp:360–370,705–728`: `sp::CombinedArgs{HcArgs, arrivals}`, 12 paired dot WGs plus collapse per token, same scratch/status and flags.
* `core/ds41_dispatch_hot.cpp:591–604`, `core/vm_ds41_dispatch.cpp:1721–1749`: `vjmicro::Args` with two strided row descriptors, one or two active projections.
* Q8 dispatch is not a literal symbol in the hot cpp. `core/vm_engine.cpp:6613` → `core/vm_dspark_straight.hpp:19–60` packs `DenseArgs` W/WS, rows, cols, M, format and six X/XS/Y triples. `core/ds41_verify_compact.hpp:160–177` validates four rows/WG and expands token pointers, retaining the grid.

## Evidence and limits

`bash build.sh vj_ds41_verify_macro_router vj_ds41_verify_pmc_hc6 vj_ds41_verify_micro_batch vj_dspark_straight` uses TheRock 7.12 `hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none`, repo flags and offload unbundling. `bash check.sh` runs CPU checks, `vj_strict_gate.py` with repo manifest/ISA scanner, source scans and `abi.map`, metadata checks, `git apply --check` and the repo privacy audit. See `cpu.log`, `baseline.log`, `gate.log`, `privacy.log`, `SHA256SUMS` (names relative to `hsaco/`). All four images pass; all five targets ≤40 VGPR, no private scratch or spills, no flat or s_bfe_i64. Each target is under 16 KiB. **Whole-object exception:** `vj_dspark_straight.hsaco` retains all 27 required exports; its aggregate `.text` is 83,824 B, not ≤16 KiB. Other objects have aggregate `.text` 11,392 / 12,340 / 4,780 B (router/HC/micro).

`parity.cpp` checks the patched host fold and CPU emulation of LDS ownership, logits, shifted-key selection against reference, IDs and weights, including ties and intentional corruption. E=6/64/65/136/384 at M6 and E136 at M2/M12, K5120. Also checks changed HC reduction ordering, RMS lane chains and Q8 word addressing/FMA chains. Repo macro CPU replay M2–12 and RMS quant CPU suite pass. These are CPU comparisons, not execution of device code, full HC output validation or end-to-end model token parity. The separate standalone PMC policy test did not link without its host dependencies; see `DIAGNOSIS.md`.

Coordinator acceptance still needs paired silicon MRI and output checks (logits, IDs/weights, schedule, HC flags and quantized bytes, RMS outputs, projection and final accepted tokens). Check the router counter resets across repeated launches. Roll back host grid and router object together if reverting.
