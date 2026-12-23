# W43A — DSpark Ultra V2 (offline candidate)

**Not silicon-qualified.** The supplied 4.716 ms → ≤1.800 ms objective requires saving 2.916 ms (2.62×). No GPU was accessed. Neither the latency target nor exact real-model TP3 greedy parity has been demonstrated. Keep the candidate off until both are checked.

## Selection and scope

Add `VJ_DS41_DSPARK_ULTRA_V2=1` to the same DSpark configuration as the baseline. This implies Ultra Draft and straight scheduling, not DSpark itself or a change to the weight recipe, shortlist, or verifier. With the new flag absent, the old objects and schedule remain selected. Only the draft consumes the new code object. The three-proposal M4 mock binds **74 vs 68 packets per rank**, still zero draft VM packets: three extra WoA prep launches and three extra local argmax launches. No new host round trips or TP collectives.

- **W4 WoA:** quantize each 32-value activation block once with the existing Q8 conversion, then consume code vectors and scale/sum metadata from flow-owned scratch in a four-row WG. At R=1024 this eliminates 255 of 256 repeated conversions per input block. The `M=5, G=8, Dg=4096` packed image is 204,800 B. This trades compute for scratch traffic; it is not a 256× time prediction.
- **W4A4 Q-B and O-B:** stage up to 96 input blocks in LDS for eight output rows, grouped weight loads, M3/M5 specializations. Keep lane `b % 32`, block order, FMAs and XOR tree; substituting the verifier octet tree would change rounding. Non-W4A4 tiles stay on their original path.
- **Markov bias:** pack only after local row gathering on the fast wave path. Use BF16 only for exact upper-half values. Otherwise try a signed byte per element plus one FP32 scale per 32, bit-check every reconstruction including signed zero, or keep the original FP32 image. Logical sizes are 2, 1.125 or 4 bytes/value; the allocation budget remains conservative. Preserve the FP32 wave's consecutive pairs, not the BF16 router reduction. Serial and small workgroup paths are unchanged.
- **Argmax:** 64 independent partial WGs and a single final wave; use the existing score/global-ID order for contiguous and mapped rows. Only the final packet participates in the existing epoch-patched TP mailbox. The 512 B partial image is a local dataflow value.
- **MoE:** no change. `batch_dot` already shares weight reads among queries with matched routes. Down visits up to 15 route slots for M5/K3 and folds by original slot before the shared add. Changing the owner walk needs route-overlap measurements and a separate slot-order parity check.

## gfx906 code object

`build/gpu-gfx906/hsaco/vj_dspark_ultra_v2.hsaco` SHA-256 `4784bce9b9d15747d5605d8e413b3d1431fd3dae28aa8e4c05034f37791f89fe`. Manifest, ISA scanner and `vj_strict_gate.py --max-vgpr 40 --max-lds 9600` with the checked-in kernarg map passed. ELF inline argument offset 0 throughout. No private segment, SGPR/VGPR spills, flat instructions, LDS-direct dword loads or `s_bfe_i64`. Total text 16,280 B.

| Entry (vj_dspark_…_v2) | VGPR | SGPR | LDS B | Code B | Args B |
|---|---:|---:|---:|---:|---:|
| woa_prep | 11 | 20 | 320 | 984 | 104 |
| woa_w4 | 36 | 53 | 0 | 2552 | 104 |
| tile_w4a4 | 36 | 86 | 9600 | 4600 | 176 |
| markov | 20 | 25 | 0 | 1384 | 72 |
| argpart | 12 | 34 | 32 | 3236 | 160 |
| argmax | 11 | 44 | 0 | 3224 | 160 |

Diagnostic `--audit`: all drains OK, zero hazards. **Two low x4/wait advisories**: WoA compute 1.57, W4A4 0.82. Do not treat this as an all-green performance audit. More aggressive WoA preload variants spilled and were discarded. Final `llvm-objdump` (`build/ultra.isa`): `glc slc` pair stores at 0x6214/0x6230 → `s_waitcnt vmcnt(0)` 0x6244 → `buffer_wbinvl1_vol` 0x6264 → `glc slc` flag store 0x6290 → drain 0x62a4. Poll at 0x639c is `global_load_dword ... glc slc`; acquire invalidation 0x6478 precedes peer payload reads 0x64ec/0x6500. Winning ID store 0x61a8 drains at 0x61b0. This verifies instruction order, not live peer progress.

## Offline validation

The CPU shim runs the device bodies, comparing WoA to the original kernel and W4A4/Markov to scalar references with the original trees. Includes K tails across multiple tiles, packed-format binding and undersized-image rejection, a three-token synthetic chain, mapped ties and a deliberate partial-winner corruption. A separate converted 129280×256 synthetic Q4 upload checks every recovered value on all three shards. MockBackend checks actual TP3 bindings and proposal replay with both full and striped 32K heads; its head outputs are synthetic, not device logits.

The full `cpu-release` build and gfx906 `vegajet`, `hsaco_vj_dspark_ultra_v2`, `vj_bench_dspark_hotspots` and focused host-test targets built successfully. Tier 0 passed on 204 objects (zero disassembly findings). Targeted Tier 2 passed **17/17** CPU tests: all `test_ds41_dspark_*`, WoA W4 parity, AQL fences, tag MRI, defaults and head CPU. The gfx906 build's seven selected **host-only** tests also passed. Synthetic IDs matched `159, 3, 1095`. The privacy audit and staged diff whitespace check passed. Evidence in the worktree under `build/`: `cpu.log`, `finalgpu.log`, `judge-isa.log`, `judge-cpu.log`, `strict-final.log`, `audit-final.log`, `ultra-final.metadata` and `ultra-final.isa`.

## Coordinator handoff

1. Under the rig queue, with only the leased card visible as device 0, run `build/gpu-gfx906/vj_bench_dspark_hotspots build/gpu-gfx906/hsaco`. This was compiled only. It reports HIP-event µs and checks raw output bits for baseline vs V2 M5/M3 WoA (including prep), Q-B/O-B, 10944×256 BF16 and Q8 Markov, and mapped local argmax including both packets. It excludes peer latency and cannot establish draft time.
2. Compare the identical three-stage TP3 recipe with V2 unset vs `=1`. Keep prompt, context, shortlist, routing, sampling, clocks and warmup fixed. Require exact proposal IDs at every stage, accepted prefix counts and final greedy IDs; reject on mismatches, timeout/status or stale epochs. Use `VJ_DS41_DSPARK_MRI=1` separately to attribute packet times, then disable MRI and use the original `VJ_SPEC_PROF=1` wall interval for the ≤1.8 ms decision. Check net decode rate as well as draft time. Roll back by unsetting V2.
