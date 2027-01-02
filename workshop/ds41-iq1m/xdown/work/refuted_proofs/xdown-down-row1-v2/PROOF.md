# Iron Rule Proof: xdown-down-row1-v2

## Claim (forecast before code — NOT a measurement)
Dedicated one-row (`M=1`) IQ1_S routed Down kernel `vj_ds41_iq1m_down_row1_f32_iq1s` (`ops/kernels/vj_ds41_iq1m_down_row1_iq1s.hip`, `IqDownM6F32Args` ABI) built from the measured lessons of `row1-all-ab2.log` and `v13-ab-c.log`.

## Model Correction from row1-v1 (`work/cards/row1-all-ab2.log`)
- `kDictB3 + kTab256 + v_fma_mix_f32` (`d1`: `37.37 us`) beat `tab8` (`42.64 us`) by `5.27 us` and `v_bfe_i32` (`45.28 us`) by `7.91 us` -> IQ1_S Down is VALU-bound on decode.
- Putting `for (ti)` outside `for (r)` forced `ds_read_b32(part) + lgkmcnt(0) + ds_write_b32(part)` + `sum32` on every block (42x instead of 1x), and conditional prefetch emitted `s_waitcnt vmcnt(0)`.
- `block = 384` (6 waves/WG) capped occupancy at `3 WGs/CU = 18 waves/CU` (spilled to 2nd batch at `G=240` -> `+11.7 us`).

## row1_v2 Architecture & Floors (1 MI50, 60 CUs, 1.725 GHz, 862 GB/s)
- **Proven 32-lane = 1 full row** with register accumulators `totF, totS` across all 6 experts -> **0 `part[]`/`tacc` LDS**, **1 exact `lane_xor` `sum32` at end**, **0 epilogue barrier**.
- **6,144 B LDS** (`kDictB3[2048]` 4 KiB + `kTab256[256]` 2 KiB), 1-shot parallel `uint4` prologue at `block = 512` (384 of 512 threads issue 1 `global_load_dwordx4` in parallel).
- **Exact 60-CU grid**: `block = 512`, `G = 180` WGs (`3 WGs/CU = 24 waves/CU = 6 waves/SIMD`, max `88` rows/CU vs `96` in `v11`, zero wasted empty WGs vs `640` in `v11`); A/B compared against `block = 512 G = 160` and `block = 256 G = 320 / 360`.
- **Unconditional `AHEAD=1` row/block software pipeline** (`for (b = 0; b + 1 < n; ++b)` + peeled `n-1`) with precomputed lane offsets + scalar `soffset` -> guaranteed `s_waitcnt vmcnt(3)` overlap and 0 inner-loop address VALU.
- **Forecast**: launch `~4.5 us` + 1-shot LDS prologue `~1.0 us` + epilogue `~0.4 us` + pipelined 24-wave block loop `~13.5-15.0 us` = **`~19.5-21.0 us`** (vs `34.27 us` `v11`, budget `<= 22 us`).

## Measurement (pending card 1 A/B run)
To be filled after `card.sh` run.
