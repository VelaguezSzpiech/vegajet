# Six-row dense mixpair: fold both rank-0 HC mix launches into dense Q5_K launches

## Claim
At M=6 the flow launches `state_mix_m6` (60 WGs x 256) twice per layer on rank 0:
once after CSA (attention coefficients) and once after shared Down (FFN
coefficients).  Both read streams/scrivello data that is ready well before their
launch and write only `coeffs_out`.  Fold each mix into a rank-0 dense Q5_K
launch (the per-layer q_b launch and the shared-expert Down launch), using the
exact same `vjstate::mix<6>` branch and the exact same `dense_q5k_m6` body with
`blockIdx.x - 60` as the dense workgroup index.  Two AQL launches per layer are
removed with no arithmetic change: same mix code, same dense code/FMA order,
same output bits and arrival-counter reset.

## Resources / why the slot fits
Measured object resources (`vj_strict_gate.py`): `state_mix_m6` 63 VGPR,
796 B LDS, 4,976 B text, 60 WGs x 256; `dense_q5k_m6_f32` 64 VGPR,
13,312 B LDS, 14,480 B text, block 256, 16 rows/WG.
Combined branch-disjoint kernel: <=64 VGPR, LDS 13,312 + 796 = 14,108 B
(<=16,384 B for 4 WGs/CU), estimated text ~19 KiB (<24,576 B), launch_bounds
(256,4).  Same switch `mixpair` (bit 25) as the measured M1 mixpair.

## Launch budget
Two separate mix launches removed per layer on rank 0; UPDATE 50/step_model
LAUNCH_US = 4.7 us each: 2 x 4.7 = **9.4 us/layer = 376 us per six-row step**
(40 layers).  Not additive with the M1 mixpair (M=1 vs M=6 paths exclusive).
Mix work itself is unchanged; any extra occupancy gain is not claimed.

## Iron Rule
`ram-prove --model ds41_iq1m_tp3 --proposal p.json`: PROVED,
8474.639 -> 8411.972 us model bound (not a whole-step measurement).
Expected by measured history: 331 us/step (range ~218..501).

## Refuted if
Any dense output or 24-float coefficient block differs bitwise from separate
`state_mix_m6` + `dense_q5k_m6`, arrival counter does not reset, gate
VGPR/LDS/text/spill fails, or the two-shape one-card combined probe saves less
than 9.4 us/layer.

## Status
Proof written before kernel source/card probe (UPDATE 97).  Result to be added.
