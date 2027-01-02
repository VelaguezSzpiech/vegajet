# Iron Rule Proof: xdown-down-row1-v3

## Claim (forecast before code — NOT a measurement)
Final decisive test of standalone `M=1` IQ1_S routed Down (`vj_ds41_iq1m_down_row1_f32_iq1s`) comparing two architectural upgrades over `row1_v2` (`34.41 us`, `PASS`) and `v11` (`34.35 us`):
1. **Variant A (`both_ahead`)**: Restores `v11`'s batched `eval_both_one` (halving `lgkmcnt` stalls from 6 to 3 per 2 wave-blocks) inside `row1_v2`'s `B=512 G=180` (`24 waves/CU`, `84..86 rows/CU`, 1-shot parallel `6,144 B` LDS, 0 `tacc`, 1 `sum32`, 0 epilogue barrier) + unconditional `AHEAD=1` block prefetch (`n=3` unrolled or `b+1` pipelined).
2. **Variant B (`tab16_b768`)**: Direct `32,768 B` `FP16x8` table `tab16[2048]` (`1` single `ds_read_b128` per wave-block, ZERO `ds_read_u16`, ZERO 2-stage dependent `lgkmcnt`, `-25%` VALU = `19` VALU/wb via factored `delta * sx`) at `B=768 G=120` (`2 WGs/CU * 12 waves/WG = 24 waves/CU = 6 waves/SIMD`).

## Measurement (pending card 1 warm + cold-interleaved A/B run)
Per UPDATE 66 & 67: if neither beats `34.35 us` cleanly, stop standalone `m=1` IQ1_S Down and pivot to shared+routed Down launch fusion (`-13 us/layer`) and `m=6` Down improvements.
