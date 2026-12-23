# DS41 M-token verify: register-pipelined gate/up V5

`VJ_DS41_VERIFY_GU_V5=1` selects V5 for staged Q3/W4 gate/up (M=2–6), ahead of V4 and V3. Unset or `0` leaves the previous schedule and does not probe or load either V5 ELF. V5 reuses both V3 prep entry points and the unchanged `GuScratch`/`GuArgs` layout; it does not enable V3 WoA. Template replay still patches CoPrune on prep and the down consumer, not on V5 compute.

One routed owner uses the two half-waves for different rows. Two owners use the same weight row and one owner per half-wave. Both paths reuse each Q8_1 activation block for gate and up. The shared and larger routed cohorts run two phases over compact owner pairs. Each 32-lane dot keeps V3's five ordered FMAs and XOR reduction. Two weight blocks are issued before the first dot; the fifth block is loaded without looking past the row. The only LDS allocation is the gate/up row results, with one barrier before SwiGLU.

Offline gfx906 evidence (TheRock 7.12, `build/gpu-gfx906/hsaco/`):

| Compute entry | VGPR / SGPR | LDS | `.text` | x4 / full VM wait |
|---|---:|---:|---:|---:|
| `vj_verify_gu_m4_v5` | 37 / 66 | 1,024 B | 9,664 B | 33 / 12 = 2.75 |
| `vj_verify_gu_m6_v5` | 38 / 69 | 1,536 B | 11,412 B | 45 / 18 = 2.50 |

Both pass the CMake strict gate and ISA audit: no spills, atomics, LDS-direct dword loads, or `s_bfe_i64`; 192-byte explicit kernargs with hidden X/Y/Z counts at 192/196/200. The CPU oracle covers 120 combinations of width, owner count, CoPrune off or KMIN=2 with MAX_UNIQUE=8/10, and prequantized or FP32 input. A mock dispatch test covers prep selection, cached CoPrune replay and V4/V5 cache isolation. These are static and CPU results, not a live bandwidth or token-parity measurement.
