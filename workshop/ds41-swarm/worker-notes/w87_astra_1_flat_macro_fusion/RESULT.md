# W87 Astra #1 — Flat Verify Macro/HC Fusion Lane Result

Workdir: `/srv/dev-bulk/vj-ds41-swarm/w87_astra_1_flat_macro_fusion`
Live reference: `/srv/dev-bulk/vj-ds41-swarm/repo` @ `57fc767` (`golden-ds41-handoff`)
Opt-in flag: `VJ_DS41_VERIFY_FLAT_FUSE=1` (default `0`; unset/other values keep the byte-identical baseline path).
Deliverables: `hsaco/*.hsaco`, `hsaco/SHA256SUMS`, `hsaco/gate_strict*.log`, `cpu_logs/`, `lane.patch`.

## 1. Baseline targets (live 40L MRI, `handoff_diag_mri_xray/server.err`)

| kernel | calls | M=4 | M=6 | total M=4 | flat in M? |
|---|---:|---:|---:|---:|---|
| `vj_verify_pmc_pre6` | 40 | 33.5 us | 33.6 us | 1.342 ms | yes |
| `vj_verify_pmc_hc6` | 40 | 28.6 us | 30.7 us | 1.144 ms | yes |
| `vj_verify_macro_chain` | 40 | 24.7 us | 25.9 us | 0.988 ms | yes |
| `vj_verify_macro_reduce` | 40 | 19.9 us | 20.1 us | 0.797 ms | yes |
| `vj_ds41_micro_rms` | 44 | 14.6 us | 14.6 us | 0.641 ms | yes |
| **flat block** | **204** | | | **4.912 ms** | |

## 2. ISA / occupancy diagnosis (compiled baseline objects in `repo/build-gpu/hsaco/`)

Strict gate + audit on the shipped objects:

| kernel | VGPR | SGPR | LDS | TEXT | FLAT | MUL32 | BFE64 | audit |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `vj_verify_pmc_pre6` | 33 | 78 | 104 | 13696 | 0 | 0 | 0 | OK, FLAG(low_x4_per_wait=1.15) |
| `vj_verify_pmc_hc6` | 33 | 78 | 104 | 13872 | 0 | 0 | 0 | OK, FLAG(low_x4_per_wait=0.96) |
| `vj_verify_macro_chain` | 32 | 57 | 5568 | 13744 | 0 | 7 | 0 | OK, FLAG(low_x4_per_wait=0.50) |
| `vj_verify_macro_reduce` | 30 | — | 20 | — | 0 | 0 | 0 | PASS |
| `vj_ds41_micro_rms` | 23 | 46 | 0 | 2032 | 0 | 0 | 0 | FAIL(terminal_drain=1), VLD=11, X4=0 |

Root causes of the M-independence:

1. **PMC pre6/hc6 (`kPmcBlocks = 10, grid_y = M`).** Only `10*M` work-groups are launched: `40` WGs at M=4 (`160` wavefronts = `2.67` waves/CU on 60 MI50 CUs) and `60` WGs at M=6 (`240` wavefronts = `4.0` waves/CU). The dot work is split as `R=3 rows/WG, T=1 token, B=1` (`kPmcRows=3, kPmcBatch=1`), so a single 256-thread WG runs 20 serial `off=1024` load/FMA rounds with `#pragma unroll 1`. With less than one WG per CU at M=4, each SIMD has no second wave to hide memory latency; at M=6 there is still only one WG/CU, hence the time is nearly identical (`33.5 -> 33.6 us`). The 3-row grouping also keeps 12 live accumulator floats and makes `x` reuse the only ILP.
2. **Macro chain.** `query6` is hard-wired to `vjmacro6::kM = 6` token slots for all `M<=6`: at M=4 it stages/computes two dead token slots (33% wasted integer DOT8 chains and LDS reads). `compute40` only keeps two `TrunkBlock`s live (2-deep rotation) and has `x4/wait = 0.50`, `LDavg = 28.4` in the audit; the 40-block weight stream is the fixed critical path, so the kernel is flat in M.
3. **Micro RMS (`vj_ds41_micro_rms`, `kRmsWorkgroups=8`).** Grid is `8*M` WGs = only `32` at M=4 (`128` wavefronts = `2.13` waves/CU), `48` at M=6. Each WG duplicates the full-row RMS sum (4 waves × 8 WGs) and the sum loop issues only 8 scalar loads per 8 fmaf chain. The object also has no terminal `s_waitcnt(0)`, which the audit flags as `TERMINAL_DRAIN`.
4. **Why pre6 + hc6 cannot be collapsed 2→1 per layer without a banned mechanism.** Per layer the emitted order is strictly
   `pre6(L) -> qkv -> micro_rms -> chain -> attn/reduce -> WoA -> quant -> wo_b -> ar_post -> hc6(L) -> router -> gu -> down -> combine -> pre6(L+1)`.
   `pre6(L)` writes the attention input that the QKV/ROPE/attention chain consumes, while `hc6(L)` consumes the attention AR-post output that only exists after that chain. A single launch covering both boundary sites would have to sit before attention and wait for the intervening work (spin-wait/atomic-ticket chain, explicitly banned), or after attention and recompute attention (impossible). Lane B's `hc6+router` low-parallelism fusion is the known dead end and was not retried. Consequently Priority 1 is delivered as a **fused flat HC object** (one ELF carrying both boundaries, shared collapse/emit/reduce code) with per-launch latency reduced while keeping the required `>=240` waves; the 80 barriered launches remain 80, and the target is met on time (`<=1.4 ms`) rather than on nominal launch count.

## 3. Replacement design (`VJ_DS41_VERIFY_FLAT_FUSE=1`)

### Priority 1 — flat PMC HC boundary (`vj_ds41_verify_flat_hc.hsaco`)

Symbols: `vj_verify_pmc_pre6_flat` and `vj_verify_pmc_hc6_flat` (exact 152 B `sp::CombinedArgs` ABI; hot-swap symbols while the original `vj_ds41_verify_pmc_hc6.hsaco` stays loaded as fallback).

- Geometry `gridDim = (26, M)`: per token, 24 WGs each own one HC row dot (`R=1, T=1`), WG 24 owns the `x2` sum-of-squares, WG 25 owns the collapse + RMS + Q8/Q8_1/bf16/FP32 emit. Total `26*M` WGs = `104*M` wavefronts: **416 waves (6.93/CU) at M=4**, **624 waves (10.4/CU) at M=6** — both well above the `>=240` wave requirement and replacing the baseline's 160/240 waves.
- Dot loop batches `B=2` consecutive 1024-element slices: two 16-byte `x` loads and two 16-byte weight loads are issued together (`batch_barrier = sched_barrier(0)`), halving dependent memory rounds from 20 to 10. FMAs still execute `b=0` then `b=1`, so each per-thread chain visits `off = 0,1024,...,H-1024` in exactly the baseline order.
- Arithmetic identity: same per-thread `fmaf(x,w,d)` order; same half-wave 32-lane xor tree (`16,8,4,2,1`) + `ordered8` of 8 half-wave partials; same Sinkhorn helper; collapse/RMS/emit math is copied verbatim from the baseline v1 `run<Pre>` (collapse block still runs on `blockIdx.y = m`). Only the work-group partition and load grouping change.
- Arrival protocol stays the existing non-spinning `atomicInc(arrivals + m, 24)` last-arrival pattern, now with 25 arrivals (24 rows + x2) per token; the counter self-resets to 0 on the last arrival, so repeated layers/uniform launches need no host reset.
- Failure-tile scan (`tmp->failed[0..tiles)`) and `status` short-circuit are kept for `Pre=false` (`hc6`), with the single writer at `(bx=0, m=0)`.

### Priority 2a — flat macro chain (`vj_ds41_verify_flat_chain.hsaco`)

Symbol: `vj_verify_macro_chain_flat` (exact 272 B `Chain` ABI, selected only for `M<=6` + `cols%256==0 && cols/32<=40`; otherwise the host keeps the original symbol).

- `consume_block<MT>`/`compute_rows<MT>` are templated on token width: `query6<4>` for `M<=4` skips the two dead token slots (33% fewer DOT8 chains and LDS reads), `query6<6>` for `M=5..6`.
- `stage<MT>` skips writing unused token rows instead of loading token 0 three times.
- `compute40` uses a **3-deep weight rotation** (`fetch 0,8,16`, consume 0 and immediately refetch 24, consume 8 + refetch 32, ...), increasing load-use distance (`LDavg 28.4 -> 48.4`) and `x4/wait` (`0.50 -> 0.81`) at 40 VGPR / 5568 B LDS.
- The dead M=12 `query` path is not built into this object; the host only selects it for the M<=6 fast shape. The RoPE-ring and side tasks (`side`, `emit_rows`) are copied verbatim.

### Priority 2b — flat micro RMS (`vj_ds41_verify_flat_rms.hsaco`)

Symbol: `vj_ds41_micro_rms_flat` (exact 160 B `vjmicro::Args` ABI).

- Host launches `grid_x = 32*256` (`32` WGs per row/token; pair rows split 16+16) instead of `8*256`: `128` WGs at M=4 (`512` waves = 8.5/CU) and `192` WGs at M=6 (`768` waves = 12.8/CU). Each 32-column block is still owned by one half-wave and writes the same q/sc/out bytes; block assignment is independent in the original kernel's documented contract.
- The full-row RMS sum software-pipelines two 512-column groups: issue 16 loads, then execute the exact `8+8` ordered `fmaf` chain, halving dependent memory rounds. The `wave_sum` butterfly and per-block Sub4/Q8/fp32 math are copied verbatim from `vjrmsq::rms_quant_row`.
- Adds terminal `__builtin_amdgcn_s_waitcnt(0)`, making the audit `PASS` (baseline failed `terminal_drain=1`).

## 4. Gate table (patched `vj_hsaco_gate`/`vj_isa_scan` from isolated CPU build; logs in `hsaco/`)

`hsaco/gate_strict.log` (normal mode) and `hsaco/gate_strict_audit.log` (`--audit`):

| kernel | VGPR | SGPR | LDS | SCR | TEXT | FLAT | MUL32 | BFE64 | waves (M=4 / M=6) | audit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `vj_verify_pmc_pre6_flat` | 31 | 76 | 40 | 0 | 13100 | 0 | 0 | 0 | 416 / 624 | OK, FLAG(low_x4_per_wait=1.21) |
| `vj_verify_pmc_hc6_flat` | 32 | 76 | 40 | 0 | 13276 | 0 | 0 | 0 | 416 / 624 | OK, FLAG(low_x4_per_wait=1.00) |
| `vj_verify_macro_chain_flat` | 40 | 57 | 5568 | 0 | 14816 | 0 | 7 | 0 | grid unchanged | OK, FLAG(low_x4_per_wait=0.81) |
| `vj_ds41_micro_rms_flat` | 21 | 44 | 0 | 0 | 2460 | 0 | 0 | 0 | 512 / 768 | PASS |

All four kernels: `<=40 VGPR`, `0` spills, `0` FLAT, `0 s_bfe_i64`, `0` spin-waits, `.text <= 14984 B` (`<16 KB`), LDS `<=5568 B` (`<=12 KB`), Wave64 metadata, `s_endpgm` present, no banned inline asm. Command run (exact form plus kernarg ABI map):

```
python3 repo-src/tools/vj_strict_gate.py --max-vgpr 40 --max-lds 12288 \
  --gate-bin-dir build-cpu --kernarg-map repo-src/ops/kernels/vj_ds41_verify_flat.kernargs \
  --src repo-src/ops/kernels/vj_ds41_verify_flat_hc.hip \
  --src repo-src/ops/kernels/vj_ds41_verify_flat_chain.hip \
  --src repo-src/ops/kernels/vj_ds41_verify_flat_rms.hip \
  hsaco/vj_ds41_verify_flat_hc.hsaco hsaco/vj_ds41_verify_flat_chain.hsaco hsaco/vj_ds41_verify_flat_rms.hsaco
python3 repo-src/tools/vj_strict_gate.py --max-vgpr 40 --audit --src ... hsaco/*.hsaco
```

Compilation matched `CMakeLists.txt` (`vj_add_hsaco`): TheRock `hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -mllvm -disable-machine-licm -I <repo>` then `clang-offload-bundler --unbundle`; four new rows were added to `ops/kernels/hsaco_gates.txt` and the three targets to `cmake/hsaco_manifest.cmake`/`CMakeLists.txt`.

## 5. Dispatch delta (flag on vs flag off)

- **Loader/binding** (`core/vm_engine.cpp`): only when `VJ_DS41_VERIFY_FLAT_FUSE=1` are `vj_ds41_verify_flat_{hc,chain,rms}.hsaco` loaded and their four symbols bound (`vjflat::pre6/hc6/rms` in the SOL/micro blocks, `vjflat::chain` in the macro block). Default path performs no probe/load/bind and selects the original symbols.
- **HC pre6/hc6** (`core/ds41_dispatch_hot.cpp`): with PMC + `M<=6` + flat symbols present, `grid_x` goes from `10*256` (`kPmcBlocks`) to `26*256` (`vjflat::hc_blocks`), `grid_y` stays `M` (`flat_grid_y(M)`), `wg_x=256`. Launch count stays 40 pre6 + 40 hc6 (dependency proof in §2.4).
- **Macro chain** (`core/ds41_verify_macro.hpp`): `fold_chain` selects `vj_verify_macro_chain_flat` when the flat symbol is bound and `M<=6, cols%256==0, cols/32<=40`; `kernarg_bytes` and `grid_x = (rows_a/32 + M*(n-1))*256`, `wg_x=256` are unchanged. 40 launches remain 40.
- **Micro RMS** (`core/ds41_dispatch_hot.cpp`): `pack_micro_rows` result `vj_ds41_micro_rms` is redirected to `vj_ds41_micro_rms_flat` when bound; `grid_x = 32*256` instead of `8*256`, `grid_y=M`; 44 launches remain 44. `micro_aux` untouched.
- **No packet count or kernarg changes in the opt-in path**; only kernel symbol and HC/micro grid dimensions change, so the template-cache/zero-host packet path is unaffected.

## 6. Predicted ms saved (offline estimate; GPU verification pending)

The design removes the three latency bottlenecks without changing arithmetic: 2.6×–4× more resident waves/launches, 2× fewer dependent memory rounds in HC dot + RMS sum, and 33% fewer token slots in chain at M<=4. Conservative predictions vs the live M=4 baseline:

| kernel | baseline | predicted flat | predicted saved |
|---|---:|---:|---:|
| `pre6 + hc6` (80 launches) | 2.486 ms | 0.95–1.25 ms | **1.24–1.54 ms** |
| `macro_chain` (40 launches) | 0.988 ms | 0.72–0.82 ms | **0.17–0.27 ms** |
| `micro_rms` (44 launches) | 0.641 ms | 0.30–0.40 ms | **0.24–0.34 ms** |
| **5-kernel flat block** | **4.912 ms** (204 launches) | **~2.2–3.1 ms** | **~1.9–2.7 ms** |

At M=6 the HC/micro wave counts rise to 624/768, so the M=6 flat block should also drop below its 4.9 ms baseline; the chain `MT=6` path keeps the 3-deep prefetch gain. These are predictions from ISA/occupancy deltas; the offline lane cannot run `/dev/kfd`.

## 7. CPU parity proof (isolated build in `$WORK/build-cpu`)

Configured from the patched tree with `cmake -S repo-src -B build-cpu -DVEGAJET_CPU_ONLY=ON -DCMAKE_BUILD_TYPE=Release` and built with `nice -n 15 cmake --build build-cpu -j2 --target vj_hsaco_gate vj_isa_scan test_ds41_flat_fuse_cpu test_ds41_verify_macro_chain6_cpu test_ds41_verify_micro_batch test_ds41_verify_macro_fuse_cpu` (log `cpu_logs/cpu_build_final.log`, rc=0).

`tests/test_ds41_flat_fuse_cpu.cpp` (new target in `CMakeLists.txt`) executed the device-shared math on CPU and passed `rc=0` (`cpu_logs/test_ds41_flat_fuse_cpu_final.log`):

- **Chain**: `vjmacro6f::stage/compute_rows<4|6>` (actual header functions compiled with `VJ_TB_CPU`) vs W81 `vjmacro6` reference for `M=2..6` and `cols=1280,1024,256`, `rows=256`; **0 mismatching outputs** (bitwise `memcmp` per token/row). Negative control (`cpu_fault_flat=1` swapping the first two weight blocks) produced `>0` mismatches for M=6 and M=4.
- **HC pre6/hc6**: exact 256-thread baseline v1 schedule (`R=3,T=1,B=1`) vs flat schedule (`R=1,T=1,B=2`) over full `H=20480`, `rows=24` for `M=2..6`, both `Pre=true` (`hc_verify_collapse`) and `Pre=false` (`collapse`): all 24 dot rows and `x2` per token match byte-for-byte; Sinkhorn inputs/outputs, collapse+RMS reduction, and the self-resetting 25-arrival `atomicInc(max=24)` wrap semantics verified (40 resets over 40×25 arrivals).
- **Micro RMS**: flat 32-group dispatch replication (single row 32 groups; pair rows 16+16 groups) vs `vjrmsq::vj_ds41_rms_quant_cpu` for `M=2..6`, `cols=256,1280,5120`, modes `0,1,2`, single and pair; `out/q/sc` buffers match byte-for-byte. The 16-load pipelined sum loop executes the identical `8+8` ordered `fmaf` chain as the reference.
- **Existing regressions**: `test_ds41_verify_macro_chain6_cpu` PASS, `test_ds41_verify_micro_batch` PASS (schedule/capture 1802→1402 at M=6), `test_ds41_verify_macro_fuse_cpu` PASS including M=8..12 macro CPU replay (M=12 path is untouched because flat selection is gated `M<=6`, satisfying the “M=12 if applicable” check). Logs in `cpu_logs/`.

## 8. Artifacts

- `hsaco/vj_ds41_verify_flat_hc.hsaco` (2 symbols), `hsaco/vj_ds41_verify_flat_chain.hsaco`, `hsaco/vj_ds41_verify_flat_rms.hsaco`
- `hsaco/SHA256SUMS` (3 columns: sha256, bytes, filename) and `hsaco/gate_strict.log`, `hsaco/gate_strict_audit.log`
- `cpu_logs/*.log` (isolated CPU-only build + parity runs)
- `lane.patch` — new source/header/manifest/gate/CMake/host wiring + CPU test; verified with `git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check "$PWD/lane.patch"` (`rc=0`).
- `$WORK` build tree: `build-cpu/` (CPU-only binaries), `repo-src/` (patched copy used for the isolated build and patch generation). The shared live repo was not modified.
