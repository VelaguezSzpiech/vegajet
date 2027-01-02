# W94 short verify — offline handoff (e87223d)

**Candidate only.** No live pack, task-1022 ordered packet trace, GPU execution, timing or end-to-end greedy token verification. The supplied 503/505 totals are not enough to reconstruct exact symbol lists or attribute the 4.94/6.76 ms gaps. I did not establish the requested 10/12 ms or a 3–4 ms improvement.

## Apply and enable

- Use **`lane.patch`** and the two top-level `hsaco/vj_ds41_verify_short{,_rq}.hsaco` objects. `git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check` passed, as did a separate clean e87223d check. The shared checkout had concurrent staged M1 WoB/mega/MoE work; the main patch deliberately does not duplicate its M1 WoB symbol. The staged diff plus lane.patch also passed C++17 syntax checking in an isolated copy. No shared checkout edits.
- **Alternative only for pristine e87223d**: `standalone-e87223d.patch` instead of lane.patch, both top-level objects plus `hsaco/standalone/vj_ds41_verify_short_ar.hsaco` in the same object directory. This variant also implements M1 WoB + AR and optional quant absorption. Do not combine with the staged WoB implementation. Both patches register their symbols in `ops/kernels/hsaco_gates.txt` and carry manifest and ABI checks.
- Retain the normal SOL v2, QKV dual, micro batch, PMC, split AR v5/AR_OPT defaults. Add `VJ_DS41_VERIFY_SHORT=1` to the M1_K0 / M2_ULTRA configuration **before loading**. Default off. Use a fresh engine/clean template cache. `VJ_DS41_VERIFY_MRI=1 VJ_DS41_VERIFY_SHORT_DUMP=1` prints ordered rank-0 symbol/grid lines once per short width without extra device stamps. Compare baseline and candidate in separate sessions, not timing the dump. At HEAD the detailed MRI histogram is only armed for 4/6/12. Check mismatches, epoch progression, sticky status, repeated cached runs and both prompt regimes before promotion.

## Dispatch findings and launch budget

At HEAD, `core/ds41_dispatch_hot.cpp` builds dense, micro, HC, router, GU/down and AR steps. `core/vm_engine.cpp` assembles ranges, folds Q-B + rope/ring, attention + WoA prep and router + GU prep, applies the per-run WoB pass, then caches and patches the assembled lists. Width, position/CSA splits, actual operand aliases and strides, Engram cuts, template hits and loaded symbols matter. The pack-backed test `tests/test_ds41_verify_m12_packets_cpu.cpp` documents a historical layout, **not** task-1022. The following are structural opportunities, not a measured ranking:

1. **Dense W4A8 → micro RMS**: standalone reduction needs the complete projection, not just 24 output rows. The old ticket/spin collapse is fenced off. New exact-width entries call the existing `vjsol::run<M,kW4A8>` and use a self-wrapping last-WG election, no grid spin. All waves release, winner invalidates L1, then replays `rms_quant_row<true,6>` with the same wave64 FMA tree and disjoint 32-column blocks. Rank-local arrival word at +128 is zeroed, separate from HC/router and RQ counters. Matches exact prequantized M1/M2 producers, validated micro or flat RMS row views, strides, grids and non-collective barriers. Up to **40** layer packets. Atomic overhead and a one-WG tail may offset savings.
2. **FFN combine_v5_opt → next attention HC pre**, not directly → micro RMS. The latter consumes the intervening QKV projections. Short RQ reuses the established 40-tile BAR0 combine and striped last-arrival Q8-only HC pre, now legal for M1, separately named to avoid a stale M>=2-only object. Both folds run before full-template capture with TP3 agreement, cut/patch remapping and no wide args. Up to **39** interlayer packets, fewer at cuts or if RQ already enabled. No change to wire, epoch offset, or SYSTEM metadata.
3. **M1 specialization**: PMC selector deliberately used GU4/down4 even though M1 already launches the exact 168 GU WGs. SHORT uses existing M1-capable GU2/down2; M2 Ultra already uses them, not GU4/down4. No packet credit for this switch. At clean HEAD M1 was excluded from the WoB pass; the standalone variant uses the existing 128-row tile / 40-tile collective specialized to one token. Up to 40 dense+AR merges and 40 optional private-quant absorbs. M2 Ultra already has this optimization. Macro chain and attention remain separate: the latter needs completed ring writes and query data across WGs; removing the fence without another ownership scheme is unsafe.

**Count bounds:** main patch up to 40 + 39 = **79** layer launches per width under the stated assumptions (503→424, 505→426 if all match). Standalone M1 may remove 40–80 more. These are arithmetic scenarios, not observed counts. M2 does not have a demonstrated 80–120 reduction. Even 120 removals would require 25–33 µs saved per removal for 3–4 ms; launch count alone cannot show this.

## Offline evidence

`build.sh` used TheRock 7.12 `hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none`, direct unbundling, no CMake build. `STANDALONE=1` requires the alternative source patch. The requested shared `tools/vj_strict_gate.py --max-vgpr 40` passed on every artifact. ELF `hidden_block_count_x` and spill fields checked with llvm-readobj; zero SGPR/VGPR spills, scratch, FLAT, BFE64 throughout. `SHA256SUMS` records the artifacts.

|symbol|VGPR|LDS bytes|kernel text|kernarg|
|---|---:|---:|---:|---:|
|vj_verify_short_rms1|35|2020|4060|272|
|vj_verify_short_rms2|35|4036|4692|272|
|vj_ds41_verify_short_rq|37|1008|7104|280|
|vj_ds41_verify_wob_ar_v6_m1 (alternative)|29|1252|4760|232|

Object `.text` sizes: 8788, 7104, 4760 B. C++17 `clang++ -I. -Iinclude -fsyntax-only core/ds41_dispatch_hot.cpp core/vm_engine.cpp` passed. CPU tests built with clang++ C++17 `-O2 -ffp-contract=off`:

- `test_ds41_verify_combine_rq_cpu`: TP3 pair matching, corrupted grid/missing counter/cuts/patch declines, remapping; 84 HC rows M1–6, RMS, Q8 and scales, corruption rejected.
- `test_ds41_verify_lean_m2_cpu` (`VJ_M1_ORACLE_ONLY`, section GC): dense, GU codes/scales/sums, down partials and combine7 M1 vs M2/M6 row zero.
- `rms_replay.cpp`: 36 synthetic rows, 4×8 vs 1×6 half-wave schedules, FP32/code/scale bits and argmax corruption check. CPU schedule replay, not an ISA memory-order proof.
- `test_ds41_verify_ultra_cpu`: M1–3 inline W4A4, scales, outputs, synthetic argmax and negative control. Alternative `test_ds41_verify_wob_ar_v6_cpu`: 120 TP3 replays, both banks, HC, timeout and packet declines.
- `git diff --check`, privacy audit and patch checks passed. No GPU tools or GPU binaries used. Silicon coherence, actual fold hits, row-0 token parity and speed require coordinator validation.
