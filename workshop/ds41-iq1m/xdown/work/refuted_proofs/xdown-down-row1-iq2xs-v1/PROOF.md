# Iron Rule Proof: xdown-down-row1-iq2xs-v1

## Claim (forecast before code — NOT a measurement)
Add dedicated one-row stationary-activation IQ2_XS routed Down kernel `vj_ds41_iq1m_down_row1_f32_iq2xs` (`ops/kernels/vj_ds41_iq1m_down_row1_iq2xs.hip`, `IqDownM6F32Args` ABI, `M=1` only; `M=2..6` untouched) replacing `v7` (`43.74 us` at `m=1`, 6 slots) on 4 IQ2_XS Down layers.

## Floor Analysis (1 MI50 / gfx906, 60 CUs, 1.725 GHz, 862 GB/s)
Workload: 6 experts x `5120 x 768` IQ2_XS (`74 B/block`, `3` blocks/row = `222 B/row`, `92,160` blocks = `768` wave-blocks/CU).
- **HBM2 bytes floor**: `92,160 * 74 B = 6.820 MB` -> `7.91 us` at `862 GB/s`.
- **VMEM issue floor**: `3` loads/wave-block (`ushort d`, `ushort code`, `ubyte scale`) * `768` wb/CU * `4 cy` = `5.34 us`.
- **LDS issue floor**: `1 ds_read_b64` on `4 KiB u8x8 mag[512]` (vs `4 ds_read_b64` on `8 KiB + 128 B` in `v7` — 4x less LDS traffic, `5,120 B` LDS total -> up to `12 WGs/CU`) -> `~4.5 us`.
- **Forecast**: `~17-21 us` (`-23 us/layer` vs `43.74 us` -> `-92 us/tok` across 4 IQ2_XS layers).

## Measurement (pending card 2 A/B run)
To be filled after `card.sh` run.
