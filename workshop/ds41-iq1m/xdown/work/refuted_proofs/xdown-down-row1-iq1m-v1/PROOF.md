# Iron Rule Proof: xdown-down-row1-iq1m-v1

## Claim (forecast before code — NOT a measurement)
Add dedicated one-row stationary-activation IQ1_M routed Down kernel `vj_ds41_iq1m_down_row1_f32_iq1m` (`ops/kernels/vj_ds41_iq1m_down_row1_iq1m.hip`, `IqDownM6F32Args` ABI, `M=1` only; `M=2..6` untouched) replacing `v7` (`41.77 us` at `m=1`, 6 slots) on 4 IQ1_M Down layers.

## Floor Analysis (1 MI50 / gfx906, 60 CUs, 1.725 GHz, 862 GB/s)
Workload: 6 experts x `5120 x 768` IQ1_M (`56 B/block`, `3` blocks/row = `168 B/row`, `92,160` blocks = `768` wave-blocks/CU).
- **HBM2 bytes floor**: `92,160 * 56 B = 5.161 MB` -> `5.99 us` at `862 GB/s`.
- **VMEM issue floor**: `3` loads/wave-block (`ubyte qs`, `ubyte qh`, `b64 scales`) * `768` wb/CU * `4 cy` = `5.34 us`.
- **LDS issue floor** (`DECODE=0`): `1 ds_read_u16` on `4 KiB kDict2c[2048]` (`5,120 B` LDS total) -> `2.67 us`.
- **Forecast**: `~16-20 us` (`-22 us/layer` vs `41.77 us` -> `-88 us/tok` across 4 IQ1_M layers).

## Measurement (pending card 2 A/B run)
To be filled after `card.sh` run.
