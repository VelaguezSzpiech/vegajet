# Iron Rule Proof: xdown-down-row1-iq2xs-v2

## Claim (forecast before code — NOT a measurement)
Dedicated one-row (`M=1`) IQ2_XS routed Down kernel `vj_ds41_iq1m_down_row1_f32_iq2xs` (`ops/kernels/vj_ds41_iq1m_down_row1_iq2xs.hip`, `IqDownM6F32Args` ABI) using the `row1_v2` architecture: `block = 512`, `G = 180` (`3 WGs/CU = 24 waves/CU`, `84..86` rows/CU), `8,320 B` `kMags[512] + msk[16]` loaded in 1 exact `uint4`/thread shot at `block = 512`, `v_bcnt_u32_b32` parity + `v_fma_mix_f32`, register accumulators across all 6 experts, unconditional `AHEAD=1` `vmcnt(3)` prefetch with scalar `soffset`, 1 exact `sum32` at end, 0 epilogue barrier. Forecast `44.08 -> <=22.0 us` on 4/40 layers (`-88 us/tok`).

## Measurement (pending card 1 A/B run)
To be filled after `card.sh` run.
