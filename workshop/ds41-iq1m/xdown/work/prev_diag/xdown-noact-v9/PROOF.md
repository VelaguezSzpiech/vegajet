# Diagnostic Proof: xdown v9 noact arm (single-token activation loads removed)

## Purpose (coordinator INBOX / UPDATE 57)
Diagnostic, not a candidate. Measure how much of IQ1_S Down v9 time is the
per-block activation x VMEM load (2 x buffer_load_dwordx4 of 8 floats per lane),
before building a cooperative LDS/768-thread group version.

## Baseline (MEASURED xdown/work/cards/v9-c.log, card 1, 150 ms rests)
IQ1_S Down v9 (commit 8e479b6d): one-row slots 6/12/18/24/36 (m=1/2/3/4/6 tokens)
= 34.06/59.44/84.13/108.66/158.44 us; shared 22x36 = 151.39 us.
Single-token block loop ISA (xdown/work/build/xdown_down6_v9.isa 0x2eac..0x3070):
76 ins = 50 VALU, 6 LDS (2 ds_read_u16 + 4 ds_read_b64), 8 VMEM
(2 x buffer_load_dwordx4 for x + 2 ubyte + 4 ushort field loads), 8 waitcnt, 4 SALU.
Dynamic for m=6 slots=36: 36 tasks x 3 blocks x 1280 waves = 138,240 wave-blocks;
2 x dwordx4 per wave-block = 32 bytes/lane (32 unique lanes = 1 KiB/wave x 1280 =
1.28 MB per task-block; 36x3 -> 138 MB of x VMEM requests before L1/L2 reuse).
At 36 tasks m=1 6 slots: 23,040 wave-blocks.

## noact arm
Identical v9 source, same tables/LDS/geometry/ABI, but the single-token loop
does not issue xp.values (2 dwordx4): all 8 x operands use the per-field FP16 d
value already converted to float (vx = float(fF.d)), still 8 fmaf per field
(16 total) with the same weight LDS reads and waits. Pair loop unchanged.
Build object replaces only vj_ds41_iq1m_down_m6_f32_iq1s in a trial folder;
probe verify is expected to FAIL (diagnostic wrong output) and timings must still print.

## Forecast / decision rule
If removing x loads saves <= 5 us at m=1 6 slots and <= 5 us at m=6 36 slots,
x VMEM is not the limit and cooperative LDS/768-thread x staging will not help.
If it saves > 10 us at m=6 (or > 3 us at m=1), build the cooperative LDS /
768-thread group version (UPDATE 57) sharing one x load across 4 or 12 waves.
Refuted-if: no measurable delta (<2 us) => do not build cooperative x staging.

## BUILT OBJECT (before card run)
v9_noact.hip hsaco sha256 6cd16745...: 40 VGPR, 0 spills, LDS 8576 B, text 3096 B,
6 waves (strict gate PASS; compiler gate VERIFIED_1TO1).
Single-token block loop 0x2e7c..0x302c: 73 ins (v9 76): 50 VALU unchanged, 6 LDS
unchanged, 6 VMEM (x's 2 dwordx4 removed; 2 ubyte + 4 ushort fields remain),
8 waitcnt (unchanged), 3 SALU. Pair loop unchanged 99 ins.

## MEASURED (card 2, xdown/work/cards/noact-v9-c.log, 150 ms rests)
Verify FAIL as expected (diagnostic): down_rel 0.351/0.333; timing output continued.
IQ1_S Down v9 baseline vs noact:
m=1 slots=6: 34.06 -> 31.96 us (-2.10, -6.2%)
m=2 slots=12: 59.44 -> 56.24 (-3.20)
m=3 slots=18: 84.13 -> 79.61 (-4.52)
m=4 slots=24: 108.66 -> 103.08 (-5.58)
m=6 slots=36: 158.44 -> 150.20 (-8.24, -5.2%)
shared 22x36: 151.39 -> 141.75 (-9.64, -6.4%; pair loop unchanged, single-row tasks faster).
CONCLUSION: x VMEM loads cost ~8.2 us at 36 slots (upper bound for cooperative LDS x staging).
Build v10 cooperative LDS x staging for single-token path (2 KiB double buffer, 6 WGs/CU).
