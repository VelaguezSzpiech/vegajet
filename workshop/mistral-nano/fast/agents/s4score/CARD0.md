# s4score — Resident C++ Card 0 A/B, CPU Oracle & IronGate-Sim Benchmark (`3254e2a4` sparse scoring)

Offline preparation complete (`VJ_ALLOW_GPU=0`, no GPU, no `gpuq`, no network, no new HIP, no algorithm changes, no edits outside `/srv/dev-bulk/builds/m5n/fast/agents/s4score`). **No performance claims are made.** Card 0 A/B has not been run.

## 1. Deliverables & SHA256

All files live under `/srv/dev-bulk/builds/m5n/fast/agents/s4score` (total disk: **312 KiB**, cap 100 MiB):

| File | SHA256 | Role |
|---|---|---|
| [s4score_bench.cpp](file:///srv/dev-bulk/builds/m5n/fast/agents/s4score/s4score_bench.cpp) | `46f20ccc22d2ca950e8dade89b140be1138fea5f8f0d49c76fd84da11d7fb961` | Adapted C++17 host benchmark (`proof`, `cpu`, `sim`, `ab` modes) |
| [s4score_bench](file:///srv/dev-bulk/builds/m5n/fast/agents/s4score/s4score_bench) | `407ae6aada5928ed1049042362e5fb6f18ec6445825b8f85f67ba6eb8abff8c6` | Compiled host binary (zero warnings, `1737/1737` verified-build) |
| [build.sh](file:///srv/dev-bulk/builds/m5n/fast/agents/s4score/build.sh) | `d2634af95515e9af2dae24d6c3a6bef0e8f2847e7a5249dadf85259fac288409` | Host-only build via `bash "$B/verified-build" s4score-host` |
| [run_sim.sh](file:///srv/dev-bulk/builds/m5n/fast/agents/s4score/run_sim.sh) | `0967e4c1b7a731b877c144161f36e1d4189650065074742b340e741cdfe165f3` | IronGate CPU sim wrapper (`VJ_ALLOW_GPU=0`, `nice -n 16`, `ulimit -c 0`) |
| [SHA256SUMS](file:///srv/dev-bulk/builds/m5n/fast/agents/s4score/SHA256SUMS) | — | Checksums of deliverables + read-only inputs |
| [build.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4score/build.log) | — | Final `verified-build` log (`1737/1737`, rc=0) |
| [cpu-249984.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4score/cpu-249984.log) | — | Proof + CPU oracle (`pos=249984`, `10x1,10x2,10x3,5x4,5x6,3x10`, coarse+fine) |
| [cpu-whole-verify.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4score/cpu-whole-verify.log) | — | Bit-exact oracle cross-check vs `whole/scores.bin` (`2,457,600/2,457,600` scores, `diff=0`) |
| [cpu-synth.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4score/cpu-synth.log) | — | Synthetic CPU oracle smoke check (`pos=999`, `nmax=128`, coarse+fine) |
| [sim-std249984.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4score/sim-std249984.log) / `.json` | — | IronGate sim parity: `10x1,10x2,10x3` coarse (`pos=249984`, `nmax=128`) |
| [sim-long249984.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4score/sim-long249984.log) / `.json` | — | IronGate sim parity: `5x4,5x6` coarse (`pos=249984`, `nmax=128`) |
| [sim-causal999.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4score/sim-causal999.log) / `.json` | — | IronGate sim parity: `10x3,5x4,5x6` coarse (`pos=999`, `nmax=128`, per-row causal mask divergence inside sub-runs) |
| [sim-fine249984.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4score/sim-fine249984.log) / `.json` | — | IronGate sim parity: `10x3,5x6` fine (`pos=249984`, `nmax=128`, `blocks` offset `M*32768`, stride `2048`) |
| [sim-other999.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4score/sim-other999.log) / `.json` | — | IronGate sim parity: `2x5,4x5,1x10` coarse (`pos=999`, `nmax=128`) |
| [negative-guards.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4score/negative-guards.log) | — | Safety refusals (`VJ_ALLOW_GPU=0`, unaligned `nmax`, missing `FAKEKFD_FD`, sim `nmax>1024`) |

Read-only inputs referenced directly (not copied):
- Control `.co`: `/srv/dev-bulk/builds/m5n/release/work/n32sparse/long20_vj_m5n_r30_7.co` (`4b4546334160a2b8283cabe316ed7343e8f929506764cb225465fc16b86ed58c`)
  - Symbol: `vj_m5n_block_score` — `VGPR=20 SGPR=28 LDS=544 SCR=0 TEXT=3924 FLAT=0 MUL32=0 BFE64=0 PASS(<=40 6-wave)`
- Candidate `.co`: `/srv/dev-bulk/builds/m5n/release/work/n32sparse/long20_vj_m5n_packed_score_coarse.co` (`30c1ca245d94e927a1d0e7f821d05c5ea7b45f2114b131e183c6c91b3394edd3`)
  - Symbol: `vj_m5n_packed_score` — `VGPR=35 SGPR=21 LDS=1632 SCR=0 TEXT=9488 FLAT=0 MUL32=0 BFE64=0 PASS(<=40 6-wave)`
  - Byte-identical to `R/work/goal130/index2/long20_vj_m5n_packed_score_coarse.co` and `R/work/goal130/checks/sparse/packed_score_coarse.co`.
- Real captured Q, IW, keys: `/srv/dev-bulk/builds/m5n/release/work/goal130/merit/blocks.bin` (`e66f6a743403548c8d877679e805f7836d4951c88471322e968954f89e6fb0f0`, 170,614,892 B = 162.70 MiB, M=30, 10 independent lanes, `lane_rows=250880`, captured `pos=250006..250010`). Matches `R/work/goal130/index2/captured.sha256`.
- Live score oracle cross-check: `/srv/dev-bulk/builds/m5n/release/work/goal130/whole/scores.bin` (`df8bc09dcbb8aa0105ddcc256324efa658ca19e45fd99226053de65ae35e748f`).
- Precompiled L2 flush kernel bytes (reused read-only via `-I$B/path-b/score`, zero new HIP): `/srv/dev-bulk/builds/m5n/fast/path-b/score/flush_l2_co.hpp` (`21e8a272aa6d38106f268f450006c32e818e11a56b59c52af95bea8e11672526`).
- Thermal guard header (reused read-only via `-I$P`, constructed only in `--mode ab`): `/srv/dev/projects/m5n-fast/tools/m5n/m5n_heat.hpp`.

## 2. Adaptation Summary (`B/path-b/score` -> `s4score_bench.cpp`)

`B/path-b/score/bscore_probe.cpp` targeted the 1M-context build (`blocks` at `a.score + M * 131072`, stride `nmax >> 3`, single-lane `.idx` captures). `R/work/n32sparse/long20_vj_m5n_{r30_7,packed_score_coarse}.co` are **`3254e2a4`** builds, verified via `llvm-objdump`:
- `a.pos` at `+0x20` (`0=coarse`, `1=fine`), `a.nmax` at `+0x24`, `rows.m` at `+0x28`, `rows.runs` at `+0x2c`, `rows.lane_rows` at `+0x30`, `rows.row[30]` at `+0x34`, `rows.run[10]` at `+0xac` (`sizeof(IdxScoreLanesKA) == 216`).
- `blocks` table offset for `fine=1` is **`a.score + rows.m * 32768`** (`s_lshl_b32 ... 15` floats / `s_lshl_b64 ... 17` bytes) with row stride **`2048`** uint32s (`v_lshl_add_u32 ... 11`).
- Coarse `packed_score_coarse` (`SCORE_SPLIT=2, SCORE_KEYS=64`, block=128) computes `j = blockIdx.y * 64 + threadIdx.x / 2` with no tail check, so **`nmax` must be a multiple of 64** (`coarse: [64, 32768]`, `fine: [64, 16384]`). At `pos=249984` and block budget `2048`, coarse uses `32768` cols (covers `0..262136` keys; `valid=31249`, `masked=1519` per row at `pos=249984`) and fine uses `16384` cols (`2048 * 8`).
- Supports **multi-lane real Q & keys** directly from `merit/blocks.bin` (no duplication of Q/IW rows for any `M<=30` shape; lane-local key banks for all 10 lanes).
- Note: `R/work/goal130/index2/bench.cpp` is HSA-only (no IronGate sim path), so adapting `B/path-b/score/bscore_probe.cpp` gives unified `cpu` + `sim` + Card 0 `ab` modes with direct `hipModuleLoad` of the exact `n32sparse` `.co` files.

## 3. `3254e2a4` Equivalence Proof & Regrouping

From `3254e2a4:tools/m5n/vj_m5n_engine.cpp:1118-1122`, `packed_score_coarse` is already dispatched directly when `span.runs` covers `M<=30` with every run in `[1, 3]`. Greedy `<=3` regrouping (matching `HEAD:tools/m5n/vj_m5n_engine.cpp:1456-1473`) is an **exact byte-for-byte identity** on `LaneRows` for every `<=3`-token/lane shape:

| Shape | M | Raw runs | `3254e2a4` packed? | Regrouped runs | `LaneRows` identity | `3254e2a4` `gx` | Regrouped `gx` |
|---|---:|---:|---|---|---|---:|---:|
| `10x1` | 10 | 10 `[1]*10` | **YES** (eligible) | 10 `[1]*10` | **EXACT** | 10 | 10 |
| `10x2` | 20 | 10 `[2]*10` | **YES** (eligible) | 10 `[2]*10` | **EXACT** | 10 | 10 |
| `10x3` | 30 | 10 `[3]*10` | **YES** (eligible) | 10 `[3]*10` | **EXACT** | 10 | 10 |
| `5x4` | 20 | 5 `[4,4,4,4,4]` | NO (`run length > 3`) | 10 `[3,1,3,1,3,1,3,1,3,1]` | NO | 20 (fallback `block_score`) | 10 |
| `5x6` | 30 | 5 `[6,6,6,6,6]` | NO (`run length > 3`) | 10 `[3,3,3,3,3,3,3,3,3,3]` | NO | 30 (fallback `block_score`) | 10 |
| `2x5` | 10 | 2 `[5,5]` | NO (`run length > 3`) | 4 `[3,2,3,2]` | NO | 10 (fallback `block_score`) | 4 |
| `4x5` | 20 | 4 `[5,5,5,5]` | NO (`run length > 3`) | 8 `[3,2,3,2,3,2,3,2]` | NO | 20 (fallback `block_score`) | 8 |
| `1x10` | 10 | 1 `[10]` | NO (`run length > 3`) | 4 `[3,3,3,1]` | NO | 10 (fallback `block_score`) | 4 |
| `3x10` | 30 | 3 `[10,10,10]` | NO (`run length > 3`) | **FAIL** (`>10` subruns) | NO | 30 (fallback `block_score`) | 30 (fallback) |

Exact capacity bound for regrouped `packed_score_coarse`: `sum_i ceil(len_i / 3) <= kLaneRuns (10)`.

## 4. Verification Results (Offline Only)

All checks passed with the final binary (`407ae6aada5928ed...`):
- **Host build (`build.sh`)**: `s4score-host build rc=0`, 0 warnings, `1737/1737` `PROTECTED.sha256`.
- **Real capture oracle cross-check (`cpu-whole-verify.log`)**: run against `merit/blocks.bin` + `whole/scores.bin` at `--pos cap` prior to adding early `resolve_nmax` in `run_hip` (`run_cpu` path unchanged):
  - `10x2` (M=20) coarse `32768`: `655360/655360` bit-exact (`diff=0 mask_diff=0`)
  - `10x2` (M=20) fine `16384`: `327680/327680` bit-exact (`diff=0 mask_diff=0`)
  - `10x3` (M=30) coarse `32768`: `983040/983040` bit-exact (`diff=0 mask_diff=0`)
  - `10x3` (M=30) fine `16384`: `491520/491520` bit-exact (`diff=0 mask_diff=0`)
- **CPU oracle + proof (`cpu-249984.log`)**: PASS across `10x1,10x2,10x3,5x4,5x6` (coarse `32768` + fine `16384`) and safe skip of `3x10`; signed Q4 nibble vs shifted-16 int32 proof checked on every valid score; guarded buffer self-check PASS. Peak RSS: **220,336 KiB (~215 MiB)**, wall `6.14 s`.
- **IronGate sim parity (`sim-*.log`, final binary)**: every run checked bit-exact against both independent CPU oracle and stock `vj_m5n_block_score` with 4K-word prefix/suffix guards, mid guard, `blocks` table guard, zero residual sentinel, and exact `-inf` (`0xFF800000`) causal mask. Peak RSS: **~395 MiB** (well under 700 MiB):
  - `std249984`: `10x1,10x2,10x3` coarse (`pos=249984`, `nmax=128`) — PASS `exact=1`
  - `long249984`: `5x4,5x6` coarse (`pos=249984`, `nmax=128`) — PASS `exact=1`
  - `causal999`: `10x3` (`causal=64`), `5x4` (`causal=42`), `5x6` (`causal=62`) coarse (`pos=999`, `nmax=128`, staggered across `j=125/126` inside sub-runs) — PASS `exact=1`
  - `fine249984`: `10x3` (`causal=153`), `5x6` (`causal=111`) fine (`pos=249984`, `nmax=128`, `blocks` at `M*32768`, stride `2048`) — PASS `exact=1`
  - `other999`: `2x5` (`causal=21`), `4x5` (`causal=42`), `1x10` (`causal=20`) coarse (`pos=999`, `nmax=128`) — PASS `exact=1`
- **Synthetic CPU smoke (`cpu-synth.log`)**: `10x3,5x4,5x6` coarse+fine (`pos=999`, `nmax=128`) — PASS.
- **Negative guards (`negative-guards.log`, final binary)**:
  - `VJ_ALLOW_GPU=0 --mode ab` -> `rc=2` refused
  - `--nmax 100` -> `rc=2` refused
  - `--mode sim` without `FAKEKFD_FD` -> `rc=2` refused
  - `--mode sim --nmax 2048` -> `rc=2` refused (before `hipInit`)

## 5. Bounds (per Shape, `lane_rows=250880`, Real `blocks.bin`)

| Shape | M | Phase | `nmax` | Ctrl `(grid, block)` | Cand `(grid, block)` | Keys MiB | Score+Guards MiB | IQ+IW B | Flush MiB (`ab`) | Total Dev MiB (`ab` / `sim`) |
|---|---:|---|---:|---|---|---:|---:|---:|---:|---:|
| `10x1` | 10 | coarse | 32768 | `(10x512, 64)` | `(10x512, 128)` | 162.70 | 1.36 | 5,440 | 64.00 | 228.06 / 164.06 |
| `10x2` | 20 | coarse | 32768 | `(20x512, 64)` | `(10x512, 128)` | 162.70 | 2.69 | 10,880 | 64.00 | 229.39 / 165.39 |
| `10x3` | 30 | coarse | 32768 | `(30x512, 64)` | `(10x512, 128)` | 162.70 | 4.02 | 16,320 | 64.00 | 230.73 / 166.73 |
| `5x4` | 20 | coarse | 32768 | `(20x512, 64)` | `(10x512, 128)` | 162.70 | 2.69 | 10,880 | 64.00 | 229.39 / 165.39 |
| `5x6` | 30 | coarse | 32768 | `(30x512, 64)` | `(10x512, 128)` | 162.70 | 4.02 | 16,320 | 64.00 | 230.73 / 166.73 |
| `10x3` | 30 | fine | 16384 | `(30x256, 64)` | `(30x256, 128)` | 162.70 | 4.02 | 16,320 | 64.00 | 230.73 / 166.73 |
| `5x6` | 30 | fine | 16384 | `(30x256, 64)` | `(30x256, 128)` | 162.70 | 4.02 | 16,320 | 64.00 | 230.73 / 166.73 |

Note: device score buffer is always allocated for `M=30` (`4.02 MiB` max); table reports per-shape guarded transfer size. `sim` allocates `0 MiB` flush buffer; `ab` defaults to `64 MiB` (`--flush-mib 0` runs warm/resident).

## 6. Runnable Commands

```bash
S=/srv/dev-bulk/builds/m5n/fast/agents/s4score
cd "$S"

# 1. Host-only rebuild (via verified-build, zero new HIP)
B=/srv/dev-bulk/builds/m5n/fast P=/srv/dev/projects/m5n-fast VJ_ALLOW_GPU=0 bash build.sh

# 2. Equivalence proof only (instant, no files needed)
VJ_ALLOW_GPU=0 ./s4score_bench --mode proof

# 3. CPU oracle + proof on real blocks.bin at 249984 (coarse + fine)
VJ_ALLOW_GPU=0 ./s4score_bench --mode cpu --pos 249984 --shapes 10x1,10x2,10x3,5x4,5x6,3x10 --phase both

# 4. CPU oracle cross-check vs live whole/scores.bin (exact captured positions)
VJ_ALLOW_GPU=0 ./s4score_bench --mode cpu --pos cap --shapes 10x2,10x3 --phase both \
  --no-proof --verify-scores /srv/dev-bulk/builds/m5n/release/work/goal130/whole/scores.bin

# 5. IronGate CPU sim parity (reduced slice, nmax=128)
bash run_sim.sh std249984  --pos 249984 --shapes 10x1,10x2,10x3 --phase coarse --nmax 128 --no-proof
bash run_sim.sh long249984 --pos 249984 --shapes 5x4,5x6        --phase coarse --nmax 128 --no-proof
bash run_sim.sh causal999  --pos 999    --shapes 10x3,5x4,5x6   --phase coarse --nmax 128 --no-proof
bash run_sim.sh fine249984 --pos 249984 --shapes 10x3,5x6       --phase fine   --nmax 128 --no-proof

# 6. Card 0 A/B (NOT RUN here; requires explicit GPU authorization + gpuq lease)
# Cold 64 MiB L2 flush, 11 alternating C->N / N->C pairs on real blocks.bin at 249984:
gpuq run --cards 0 --wait 30 --max-sec 180 --purpose s4score-ab -- \
  env LD_LIBRARY_PATH=/srv/dev/opt/therock-7.12/lib \
  "$S/s4score_bench" --mode ab --pos 249984 --shapes 10x1,10x2,10x3,5x4,5x6 \
  --phase coarse --pairs 11 --flush-mib 64
# Optional warm/resident variant: replace --flush-mib 64 with --flush-mib 0.
# Optional causal-boundary check across pos=249983..249988: add --pos 249983.
```

## 7. Gates Required Before Running on Card 0 GPU

1. **Authorization & queue**: Obtain GPU authorization, check `/usr/local/bin/gpuq explain --cards 0`, and launch exclusively via `gpuq run --cards 0 ...` with `gpuq verify` inside the job wrapper if required. Do not run with `VJ_ALLOW_GPU=0`.
2. **Integrity**: Verify `sha256sum -c "$S/SHA256SUMS"` and confirm `PROTECTED.sha256` (`1737/1737`).
3. **Thermal & regulator**: `s4score_bench --mode ab` enforces `HeatGuard` (`/etc/workstation/llm-thermal.conf`: junction pause 88 / resume 78 °C, HBM pause 71 / resume 64 °C) before start and between pairs; ensure `/sys/bus/pci/drivers/amdgpu` sensors are readable and idle.
4. **Offline gates (already passed here)**:
   - Strict compiler gate (`vj_strict_gate.py --max-vgpr 48`): PASS for both `n32sparse` `.co` files (`SCR=0`, `FLAT=0`, `MUL32=0`, `BFE64=0`).
   - `3254e2a4` proof + regrouping identity check: PASS.
   - CPU oracle vs `whole/scores.bin`: PASS (`2,457,600/2,457,600` bit-exact).
   - IronGate sim parity (standard, `5x4`, `5x6`, `2x5`, `4x5`, `1x10`, causal boundary `999`, fine `249984`): PASS (`exact=1`).
5. **Memory/scope**: Card 0 VRAM needed is **~231 MiB** with 64 MiB L2 flush (**~167 MiB** with `--flush-mib 0`). This isolates only `vj_m5n_block_score` vs `vj_m5n_packed_score` (`packed_score_coarse`) on one real captured layer; full-model/multi-card speed gates remain separate. Note also that `3254e2a4` production code objects use `rows.m * 32768`, NOT the newer 1M-context `rows.m * 131072` build in `B/production/q8`.
