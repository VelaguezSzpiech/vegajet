# W39B — DS41 Verify Down v4 (offline candidate)

`VJ_DS41_VERIFY_DOWN_V4=1` independently selects v4 ahead of v3 on the TP=3 split-down paths. With the new flag unset, selection is unchanged. The v3 FP32 scratch, 112-byte compute args, and selected split AR/post code object are reused. The host template cache distinguishes the v3 and v4 symbols. **No GPU access in this lane; no measured latency or device-parity claim.** The 4.204 ms/step (40 calls) from W38_2 is the supplied live baseline, not a result of this patch.

## Kernel

- Each eight-lane row group prefetches all three K stripes (`b`, `b+8`, `b+16`): three streaming `dwordx4` code loads plus three metadata loads precede a single LLVM-inserted full VM wait. The fourth Q3 dword overlaps the next block (the first metadata word for block 23); it is not consumed and never crosses a row boundary. Each owner then streams through the three stripes in the original FMA and `sum8` order. This adds overlap to the Q3 lane payload but does not expand the weight image.
- The first wave stages six cached activation vectors per eight-lane owner group, plus scale and sum, before publishing the expert. Two LDS banks are alternated where possible. One workgroup barrier publishes the new bank and retires the previous bank; consecutive groups with more than four owners on M6 require a same-bank retirement barrier. M4 has no same-bank fallback. The closing barrier publishes the last expert's results before `combine7`. This reduces synchronization and keeps activation reads L2-cacheable; the 160 workgroups still issue their own activation reads.
- CoPrune and AcceptMoE use the same device selectors, pair admission, renormalization and first-admitted-slot ownership as v3. Wave 0 gathers its already-loaded route weights for the ordered token sums. Shared expert remains last in `combine7`. Invalid experts publish sticky status `2` with the same non-temporal store as v3, and no partial writes; both success and failure use one common terminal wait.

## gfx906 code objects (TheRock 7.12)

| Entry | VGPR | SGPR | LDS bytes | Text bytes | x4 loads / full VM waits | MUL32 |
|---|---:|---:|---:|---:|---:|---:|
| `vj_verify_down_gemv_v4_m4` | 35 | 60 | 11,784 | 9,352 | 12 / 5 = 2.40 | 0 |
| `vj_verify_down_gemv_v4_m6` | 36 | 60 | 15,896 | 9,400 | 12 / 5 = 2.40 | 0 |

Both passed `vj_hsaco_gate`, `vj_isa_scan`, and the v4 strict gate with the ABI header and source checks. Zero scratch, spills, flat ops, LDS-direct dword loads, `s_bfe_i64` and audit hazards. Hidden block counts X/Y/Z are 112/116/120. `vj_strict_gate.py --audit` reports drained exits and **flags** 2.40 against its generic 2.50 advisory threshold; this exceeds the down-v4 hard gate of 2.0. The same audit of v3 gives 0.42 (M4) and 0.44 (M6). The whole-ELF ratio is static, not measured bandwidth or dynamic wait frequency.

Unbundled artifacts under `build/gpu-gfx906/hsaco/`:

- `vj_ds41_verify_down_m4_v4.hsaco`: `78a6bd7cbe4f4cfda90fb42f45e671278ae5842fa5691131213845fb1668f55a`
- `vj_ds41_verify_down_m6_v4.hsaco`: `5ba5b9e5a7d293c24691bab7bcf96f06d74489a9ba57fa4d785cb81e9bd05d8a`

## Offline tests

The gfx906 CMake builds of `vegajet`, both widths of v3/v4, `vj_bench_verify_down`, and the focused CPU targets passed. The offline Tier 0 judge passed (`608b53ec0dbd4583b578eaaeae882dce`), as did `tools/privacy_audit.sh`. Focused CTest: `test_ds41_verify_down_v4_cpu`, `test_ds41_verify_down_v3`, and `test_ds41_verify_coprune` all passed. The v4 CPU replay compares slot and partial bits for M=1–6, including duplicate slots, both selectors, shared expert, consecutive large groups, invalid experts, and deliberate corruption. The v3 test also captures v4 dispatches on the mock TP=3 backend with template replay and v4 precedence. These are models and packet checks, not execution of device instructions. Strict-gate Python tests: 38 run, 1 skipped, no failures.

## Coordinator screen

Under the authorized Card-0 lease, run `build/gpu-gfx906/vj_bench_verify_down build/gpu-gfx906/hsaco`. It compares v3/v4 at M=4/6, U=12/20/24, with ~2 seconds of aggregate GPU-event timing in alternating batches. It checks byte-exact partials, zero success status, and sticky abort with poisoned/untouched output on invalid routes. Plain, CoPrune and AcceptMoE are checked; only plain is timed. Untimed duplicate-slot, M6 same-bank fallback and shared-only cases are also checked. Follow with live token parity and a same-routing TP=3 X-Ray before promotion.
