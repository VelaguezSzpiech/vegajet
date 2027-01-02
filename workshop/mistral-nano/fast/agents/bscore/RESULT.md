# Standalone `vj_m5n_block_score` CPU / Sim / Cold A/B Probe (`bscore`)

## Deliverables & Logs (outside `tmp/`)

- Probe source: `/srv/dev-bulk/builds/m5n/fast/agents/bscore/bscore_probe.cpp`
- 64 MiB L2 flush kernel source: `/srv/dev-bulk/builds/m5n/fast/agents/bscore/flush_l2.hip`
- Embedded flush `.co` header: `/srv/dev-bulk/builds/m5n/fast/agents/bscore/flush_l2_co.hpp`
- Build script (`bash "$B/verified-build"` wrapped): `/srv/dev-bulk/builds/m5n/fast/agents/bscore/build.sh`
- Compiled probe binary: `/srv/dev-bulk/builds/m5n/fast/agents/bscore/bscore_probe`
- Build log: `/srv/dev-bulk/builds/m5n/fast/agents/bscore/build.log`
- CPU smoke & safety test logs: `/srv/dev-bulk/builds/m5n/fast/agents/bscore/cpu_smoke.log`, `/srv/dev-bulk/builds/m5n/fast/agents/bscore/cpu_smoke_m1.log`

Temporary intermediate build files (`flush_l2.hsaco`, `flush_l2.co`) live only under `/srv/dev-bulk/builds/m5n/fast/agents/bscore/tmp/`.

## Implemented Scope

- **Capture & Key Loading**:
  - Reads `1,047,554` raw Q4 keys (`kIkeyRow = 68`) from `/srv/dev-bulk/builds/m5n/fast/bench/1047552-1.idx` (padded to `max(1048576, pos + M)` with deterministic valid Q4 tail keys so boundary blocks `130944..130946` for `M = 4, 8, 12` are at legal addresses).
  - Reads `IQ` (`M * 4 * 132`), `IW` (`M * 4`), `coarse`, `fine`, `blocks` (`M * 2048`), and `pos` from `/srv/dev-bulk/builds/m5n/fast/bench/1047552-{1,4,8,12}.idx` following `P/tools/m5n/m5n_fast_capture.inc`.
- **ABI & Kernel Layout**:
  - Nonpacked one-lane run (`IdxScoreLanesKA`, `sizeof == 216`, `rows.m = M`, `rows.runs = 1`, `rows.lane_rows = 1048576`, `rows.row[t] = (pos + t) | 0`, `rows.run[0] = 0 | (M << 8)`), matching `P/tools/m5n/vj_m5n_engine.cpp::coarse_scan`.
  - ELF64/AMDGPU `.dynsym` + `.kd` validation on CPU for `vj_m5n_block_score` (`private_seg == 0`, `kernarg_size == 216`).
  - Guarded score buffer layout: `4096` guard words (`0xA55A5AA5`) before `a.score`, output sentinel `0xDEADBEEF` over `[0, M * nmax)`, mid guard over `[M * nmax, M * 131072)`, `blocks` at `a.score + M * 131072` (checked intact as `0xA55A5AA5` in `coarse` and exact block IDs in `fine`), and `4096` trailing guard words.
- **Independent CPU Oracle**:
  - Signed Q8 query (`int8[128]` + `f32` scale) x signed Q4 nibble key (`low` = even, `high` = odd, `f32` scale), `fmaxf(dot[h] * (qs[h] * ks), 0.0f)`, `std::fmaf(iw[h], relu, score)` across 4 heads, and causal `-inf` (`0xFF800000`) when `key > pos + t`.
- **Modes**:
  - `cpu` (`smoke`): CPU-only ELF/ABI check + independent oracle + `.idx` bit-exact verification + guard layout check at `nmax=131072` and `nmax=128` (zero HIP/GPU calls).
  - `sim`: Requires `FAKEKFD_FD` (`irongate/sim/forecast`), reduced slice `nmax=128` (`16` captured top block IDs incl. boundary `blocks[t][2047]` -> `128` keys at legal addresses), 1 launch per arm (`control` vs `candidate`), full bit-exact score + guard parity check.
  - `ab` (`gpu` / `cold`): Refuses if `VJ_ALLOW_GPU=0`. Runs at `nmax=131072` (using `top(coarse[t], 16384)` block IDs for `fine`, verified superset of captured `blocks[t]`), warmup + **11 alternating cold 64 MiB pairs** (`vj_bscore_flush_l2` over `64 MiB` + `hipDeviceSynchronize()` before every timed launch; even pairs `C->N`, odd pairs `N->C`), verifying all `M * nmax` scores and all guards byte-exact on every pair.

## CLI Arguments

Positional or flag form:
```bash
bscore_probe <M> <phase> <mode> <control.co> <candidate.co|-> [blocksize=64] [keys_per_group=64] [options]
```
Options: `--part <0|1|both>` (default `0`), `--nmax <N>` (default `131072` for `cpu`/`ab`, `128` for `sim`), `--pairs <N>` (default `11`), `--flush-mib <N>` (default `64`), `--ctrl-blocksize <N>` (default `64`), `--ctrl-keys-per-group <N>` (default `64`), `--bench-dir <DIR>`.

## Verification Observed (Offline / CPU Only; No GPU / No `forecast` Executed)

1. **Build & Strict Gate (`build.log`)**:
   - All `verified-build` invocations passed (`1737/1737` `PROTECTED.sha256` intact): `bscore-flush-co`, `bscore-flush-unbundle`, `bscore-flush-gate`, `bscore-flush-hdr`, `bscore-probe` (all `rc=0`, zero warnings).
   - `vj_strict_gate.py --max-vgpr 40` on `tmp/flush_l2.co`: `vj_bscore_flush_l2` `VGPR=9 SGPR=19 LDS=0 SCR=0 TEXT=192 FLAT=0 MUL32=0 BFE64=0 PASS(<=40 6-wave)`.
2. **CPU Smoke (`cpu_smoke.log`, `VJ_ALLOW_GPU=0`)**:
   - `ELF OK` on `/srv/dev-bulk/builds/m5n/fast/production/q8/long20_vj_m5n_r30_7.co` (`group_seg=544 private_seg=0 kernarg=216`).
   - `M=1` (`part=0,1`): `131072/131072` coarse (`127` causal `-inf`), `16384/16384` fine (`6` causal `-inf`), and `128/128` reduced slice coarse & fine bit-exact vs `.idx`.
   - `M=4, 8, 12` (`part=0,1`): bit-exact vs `.idx` on all prefix keys (`< 1047552`) at both `nmax=131072` and `nmax=128`, with exact causal `-inf` counts (`508`/`1008`/`1504` coarse `nmax=131072`; `6`/`28`/`34` fine `nmax=131072` and `nmax=128`).
   - Safety refusals verified (`rc=2`): `mode=sim` without `FAKEKFD_FD`, `mode=ab` with `VJ_ALLOW_GPU=0`, and `mode=sim --nmax 131072`.
3. **Not Run Here**: IronGate `sim/forecast` and `gpuq` runs were intentionally NOT executed (left to coordinator).

## Coordinator Run Instructions

- **Rebuild**:
  ```bash
  VJ_ALLOW_GPU=0 bash /srv/dev-bulk/builds/m5n/fast/agents/bscore/build.sh
  ```
- **CPU Smoke**:
  ```bash
  VJ_ALLOW_GPU=0 /srv/dev-bulk/builds/m5n/fast/agents/bscore/bscore_probe all both cpu \
    /srv/dev-bulk/builds/m5n/fast/production/q8/long20_vj_m5n_r30_7.co - 64 64 --part both
  ```
- **Simulator Reduced Slice (`nmax=128`, no `SIM_NOPAUSE`)**:
  ```bash
  /srv/dev/projects/irongate/sim/forecast \
    /srv/dev-bulk/builds/m5n/fast/agents/bscore/bscore_probe 12 both sim \
    /srv/dev-bulk/builds/m5n/fast/production/q8/long20_vj_m5n_r30_7.co \
    /path/to/candidate.co 64 64
  ```
- **GPU Cold 64 MiB Alternating A/B (`nmax=131072`, 11 pairs via `gpuq`)**:
  ```bash
  gpuq run --cards 1 --wait 120 --max-sec 120 --purpose bscore-ab -- \
    /srv/dev-bulk/builds/m5n/fast/agents/bscore/bscore_probe 12 both ab \
    /srv/dev-bulk/builds/m5n/fast/production/q8/long20_vj_m5n_r30_7.co \
    /path/to/candidate.co 64 64
  ```
