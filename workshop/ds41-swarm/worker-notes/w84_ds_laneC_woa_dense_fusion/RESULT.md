# Lane C — dense_v5 tile/quant fusion (VJ_DS41_VERIFY_DENSE_TILE_FUSE=1)

Default is **OFF**. Everything is gated by `VJ_DS41_VERIFY_DENSE_TILE_FUSE=1`; with the flag unset the packet stream, kernels, ABI, and Raw M=1 spine are unchanged. Raw M=1 Protected RawReplay was not touched (no raw files/objects changed).

## What changed

1. **Quant absorbed into the dense consumer (zero sync, no spin).**
   `core/ds41_dispatch_hot.cpp` `push_sol()`: when a dense descriptor carries the raw-FP32 quant flag (`a.flags != 0`) and `M=2..6` with aligned raw x (`(x|x_tok_bytes)&15==0`), it no longer emits `vj_verify_dense_v5_quant`. It keeps `a.x` raw FP32, sets `a.xs=0`, `a.xs_tok_bytes=0`, `a.flags=kFuseQ` (1), and dispatches the new `*_fq` dense entry in `vj_ds41_verify_dense_v5.hsaco`.
   In `ops/kernels/vj_ds41_verify_dense_v5.hip`, `stage_fused_quant<M,F>()` quantises each 32-column block directly into the work-group's LDS `Tile` with the standalone quant's exact `max_abs4`/swizzle max/`pack_codes`/`store_codes` math and per-codec layout. There is **no cross-wave barrier, ticket, atomic, or spin**: each work-group quantises only its own K slice. Raw FP32 bytes are read coalesced (8 lanes × 16 B per block) and overlap the surrounding weight HBM traffic.
   Covers all 42 live M=6 quant launches (40× W4A4 `wo_b`, 1× W4A8, 1× Q8) and leaves `M>6` on the old path (M=12 object stays 44 VGPR; not lowered to the <=40 lane budget).

2. **Independent dense tile merge (mixed formats supported).**
   New host pass `core/ds41_verify_dense_tile_fuse.hpp` runs after packet emission (before template capture, replay-identical): adjacent independent dense packets are merged when no output/read pointer range overlaps and the second member is not patched.
   - Same-format shared-input siblings (live Q8 pair at L2/L8/L14, 512×5120 each) reuse the existing `vj_verify_dense_v5_m{4,6}_<fmt>` `DualArgs` `rows_a/rows_b` kernel, one launch instead of two.
   - Mixed-format siblings use new two-tile entries `vj_verify_dense_v5_m{4,6}_pair_{w4a4_q8,w4a4_w4a8,q8_w4a8}` (`Fuse2Args`, 208 B, canonical a=F0 < b=F1), routing `blockIdx.x < grid(a)` to tile a and the rest to tile b. The pair kernels use a shared `PairTile` union (max 12,096 B) and a low-register sequential W4A4 weight path only inside pair kernels so the combined frame stays <=40 VGPR.
   - Patches are remapped like `collapse_run`; patches on the removed member or a swapped first member refuse the merge.

3. **Template cache key**: `Ds41VerifyTemplateCache::Key::tile_fuse` keeps cached packet lists separate from the non-fused path. Confirmed `mock_reuse=1` and `full_hit=1` on warm runs, and bit-identical cached packets for all M=2..12 in `test_ds41_verify_m12_packets_cpu`.

Target files `vj_ds41_verify_woa_v3.hip`, `vj_ds41_verify_gu_woa_v3.hpp`, `vj_ds41_verify_macro_dense.hip` were left untouched: `woa_v3` is already 36 VGPR (0 LDS) and the quant is absorbed at the consumer as specified; `macro_dense` is the benchmark-only negative-control object (not loaded by the engine); `woa_v4`/`dense_v6` were skipped per the patched rule.

## Files in patch (`lane.patch`, applies cleanly to `/srv/dev-bulk/vj-ds41-swarm/repo`)

- `core/ds41_verify_dense_tile_fuse.hpp` (new)
- `core/ds41_dispatch_hot.hpp`, `core/ds41_dispatch_hot.cpp`, `core/vm_engine.cpp`
- `ops/kernels/vj_ds41_verify_dense_v5.hip`, `ops/kernels/vj_ds41_verify_sol_v2.hpp`, `ops/kernels/vj_ds41_verify_sol_v2.abi`
- `tests/test_ds41_verify_m12_packets_cpu.cpp`, `tests/test_ds41_verify_sol_v2_cpu.cpp`, `tests/test_ds41_verify_dense_tile_fuse_cpu.cpp` (new)

## Hardware gates (`ops/kernels/vj_ds41_verify_dense_v5.hsaco`)

Compiled with TheRock 7.12 hipcc `-O3 -mllvm -disable-machine-licm`, `gfx906`; audited with `tools/vj_strict_gate.py --max-vgpr 40 --max-lds 12288` and `tools/hsaco_audit.py`. All 19 kernels: **0 spills (SCR=0), 0 flat ops, LDS <= 12,096 B, .text <= 8,416 B (< 16 KiB), VGPR <= 40**; disassembly has **0 atomic instructions, 0 s_sleep/spin loops, 0 SYSTEM/BAR0 fences**. Old entries keep their original resources/contracts.

| Kernel | VGPR | LDS B | .text B | SCR | gate |
|---|---:|---:|---:|---:|---|
| vj_verify_dense_v5_m4_w4a4 | 37 | 2576 | 1804 | 0 | PASS |
| vj_verify_dense_v5_m4_q8 | 36 | 2304 | 1804 | 0 | PASS |
| vj_verify_dense_v5_m4_w4a8 | 38 | 8064 | 3280 | 0 | PASS |
| vj_verify_dense_v5_m6_w4a4 | 39 | 3856 | 2220 | 0 | PASS |
| vj_verify_dense_v5_m6_q8 | 37 | 3456 | 2328 | 0 | PASS |
| vj_verify_dense_v5_m6_w4a8 | 40 | 12096 | 4036 | 0 | PASS |
| vj_verify_dense_v5_m4_w4a4_fq | 37 | 2576 | 2384 | 0 | PASS |
| vj_verify_dense_v5_m4_q8_fq | 36 | 2304 | 2380 | 0 | PASS |
| vj_verify_dense_v5_m4_w4a8_fq | 38 | 8064 | 3604 | 0 | PASS |
| vj_verify_dense_v5_m6_w4a4_fq | 39 | 3856 | 2800 | 0 | PASS |
| vj_verify_dense_v5_m6_q8_fq | 37 | 3456 | 2904 | 0 | PASS |
| vj_verify_dense_v5_m6_w4a8_fq | 40 | 12096 | 4360 | 0 | PASS |
| vj_verify_dense_v5_m4_pair_w4a4_q8 | 37 | 2576 | 5204 | 0 | PASS |
| vj_verify_dense_v5_m4_pair_w4a4_w4a8 | 38 | 8064 | 6896 | 0 | PASS |
| vj_verify_dense_v5_m4_pair_q8_w4a8 | 38 | 8064 | 7120 | 0 | PASS |
| vj_verify_dense_v5_m6_pair_w4a4_q8 | 38 | 3856 | 6160 | 0 | PASS |
| vj_verify_dense_v5_m6_pair_w4a4_w4a8 | 40 | 12096 | 8080 | 0 | PASS |
| vj_verify_dense_v5_m6_pair_q8_w4a8 | 40 | 12096 | 8416 | 0 | PASS |
| vj_verify_dense_v5_quant | 18 | 0 | 1360 | 0 | PASS |

Full raw log: `logs/strict_gate.log`. Compiled object: `hsaco/vj_ds41_verify_dense_v5.hsaco`.

## CPU parity / tests (all PASS, logs in `logs/`)

- `test_ds41_verify_sol_v2_cpu` (now also replays the new raw-FP32 fused-quant staging bit-exactly against the dense_v3 reference for M=2..6, W4A4 K=1280/2560/2816, Q8/W4A8 K=5120): `logs/sol_v2_cpu.log`.
- `test_ds41_verify_m12_packets_cpu <pack>` default (flag off): PASS, `current pos=106 M=6 total=613`; Covers M=2..12 templates, warm `reuse=1`, `full_hit=1`; `logs/m12_packets_default.log`.
- `VJ_DS41_VERIFY_DENSE_TILE_FUSE=1 test_ds41_verify_m12_packets_cpu <pack>`: PASS, M=2..12 packet replay/cache parity; M=2..6 warm reuse=1; `current pos=106 M=6 total=568`; checks 40× W4A4_fq + 1× W4A8_fq + 1× Q8_fq, 0 quant, and 3 merged Q8 `rows_a=rows_b=512` launches; M=7..12 totals/packets unchanged (680+2m+split40) and exact; `logs/m12_packets_fuse.log`.
- `test_ds41_verify_collapse_cpu` (existing launch-collapse host pass unaffected): PASS; `logs/collapse_cpu.log`.
- `test_ds41_verify_dense_v4_cpu`: PASS; `logs/dense_v4_cpu.log`.
- `test_ds41_verify_woa_v3_fast_cpu`: PASS; `logs/woa_v3_fast_cpu.log`.
- New `test_ds41_verify_dense_tile_fuse_cpu` (mixed W4A8+W4A4 pair, same-format Q8 pair, dependency/patch refusal): PASS; `logs/dense_tile_fuse_cpu.log`.

## Dispatch delta and predicted ms

Measured in the pack CPU capture at M=6, pos=106 (current layout): **613 -> 568 packets = -45 dispatches/step** (−42 quant launches + 3 merged independent Q8 pairs at L2/L8/L14). Same -45 delta for M=2..6; M=12 unchanged (parity only, no M12 kernel change).

Predicted from the live M=6 VERIFY_MRI numbers (`quant` 42×8.5 µs = 0.357 ms, Q8 12×≈36 µs):
- Removing all 42 quant dispatches removes **≈0.357 ms** of launch/drain overhead; the fused staging replaces it with per-WG L2/L1-resident raw-FP32 reads + quant ALU (≈3.9 M values per W4A4 launch, estimated **0.10–0.25 ms** total after overlap with weight HBM traffic and L1 reuse across co-resident WGs). Net quant effect **≈ -0.10 to -0.25 ms**.
- Merging 3 under-occupied 22-WG Q8 launches (L2/L8/L14; 44 WGs still <=60 CUs) removes one launch latency per pair plus second-wave latency, **≈ -0.08 to -0.15 ms**.
- **Predicted total at M=6: ≈ -0.2 to -0.4 ms/step** (scale on M=12 would require a <=40 VGPR m12 variant; not included here). Live A/B should confirm before flipping the flag; old kernels remain the kill-switch fallback.

## Needed integrator lines (NOT edited in patch)

`ops/kernels/hsaco_gates.txt` — add these 12 lines (class stream; all also satisfy <=40 VGPR):
```
vj_verify_dense_v5_m4_w4a4_fq stream
vj_verify_dense_v5_m4_q8_fq stream
vj_verify_dense_v5_m4_w4a8_fq stream
vj_verify_dense_v5_m6_w4a4_fq stream
vj_verify_dense_v5_m6_q8_fq stream
vj_verify_dense_v5_m6_w4a8_fq stream
vj_verify_dense_v5_m4_pair_w4a4_q8 stream
vj_verify_dense_v5_m4_pair_w4a4_w4a8 stream
vj_verify_dense_v5_m4_pair_q8_w4a8 stream
vj_verify_dense_v5_m6_pair_w4a4_q8 stream
vj_verify_dense_v5_m6_pair_w4a4_w4a8 stream
vj_verify_dense_v5_m6_pair_q8_w4a8 stream
```

Optional CMake test target for the new host test (patch builds everything else without CMake edits):
```
add_executable(test_ds41_verify_dense_tile_fuse_cpu tests/test_ds41_verify_dense_tile_fuse_cpu.cpp)
target_include_directories(test_ds41_verify_dense_tile_fuse_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_verify_dense_tile_fuse_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_verify_dense_tile_fuse_cpu COMMAND test_ds41_verify_dense_tile_fuse_cpu)
```
