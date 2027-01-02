# Iron Rule Proof: xdown-down-row1-v1

## Claim (forecast before code — NOT a measurement)
Replace the `m=1` routed IQ1_S Down path (`v11`, `vj_ds41_iq1m_down_m6_f32_iq1s`, measured `33.86 us` for 6 slots on card 2) with a dedicated stationary-activation one-row kernel `vj_ds41_iq1m_down_row1_f32_iq1s` (`ops/kernels/vj_ds41_iq1m_down_row1_iq1s.hip`, `IqDownM6F32Args` ABI, `M=1` only; `M=2..6` untouched).

## Hardware Floor Analysis (1 MI50 / gfx906, 60 CUs, 1.725 GHz, 862 GB/s)
Workload: 6 routed experts, `hidden = 5120`, `inter = 768` (`nblk = 3` blocks of 256 weights = 150 B/row) -> `92,160` IQ1_S blocks (`1,536` half-wave blocks = `768` full-wave blocks per CU).
- **HBM2 bytes floor**: `92,160 * 50 B = 4.608 MB` -> `5.35 us` at `862 GB/s` (`x` is `18.4 KB` L2-resident; `y` is `20.5 KB`).
- **VMEM issue floor**: `768 wb/CU * 3 loads (ubyte + 2*ushort) * 4 cy = 9,216 cy` -> `5.34 us` (stationary `x` eliminates `51,840 -> ~144` redundant `dwordx4` activation loads).
- **VALU issue floor** (Variant A, pure-VALU 2-bit `v_bfe_i32` + factored `delta * sx`): `768 wb/CU * 36 VALU / 4 SIMDs = 6,912 cy` -> `4.01 us`.
- **LDS issue floor** (Variant A, single `ds_read_u16` on 4 KiB `kDict2c[2048]`): `768 wb/CU * ~6 cy = 4,608 cy` -> `2.67 us` (eliminates `1,536` bank-conflicted `ds_read_b64` and `2 KiB` `kTab256` fill; 5-op DPP `sum32` with `row_bcast:15` eliminates all `ds_swizzle`).
- **Latency hiding**: 2x ping-pong `AHEAD=1` row prefetch overlaps HBM2 weight latency with previous row's decode + FMA + interleaved DPP reduction.
- **Launch + prologue**: exact `G = 180` or `240` WGs (`384` threads = 6 waves = 12 half-waves = `LCM(2,3,4)` -> zero wasted empty WGs, `5,120 B` LDS -> up to `12 WGs/CU`, `<= 40 VGPR` -> `6 waves/SIMD`).
- **Forecast**: `~15-20 us` per layer for 6 slots (`-14 to -19 us/layer` vs `33.86 us`, `-360 to -490 us/tok` across 26 IQ1_S layers; amortized `-9.7 us/layer` across 40 layers -> `layer_overhead_us: 549.2 -> 539.5`).

## Exactness
Exact FP32 activations (`x[0..7]` and `sx = sum(x[0..7])`), factored `(q_k + delta) * x_k = q_k * x_k + delta * sx` with `q_k in {-1, 0, +1}`, `delta = +/-0.125`. Verified on CPU against `ggml_vec_dot_iq1_s` and on GPU (`add=0/1`, mixed widths `512/768/1024`) to `relL2 < 1e-6`.

## Measurement (pending card 2 A/B run)
To be filled after `card.sh` run.
