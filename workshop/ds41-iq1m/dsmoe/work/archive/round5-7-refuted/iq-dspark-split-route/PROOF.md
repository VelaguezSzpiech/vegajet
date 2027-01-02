# Iron Rule Proof: `iq-dspark-split-route` (route-owner expert kernels with shared/duplicate weight reuse)

## Scope and ruling
DSpark draft routed 3-bit experts (128 experts, top-3, 3 layers, 5 rows) and their router on
3x MI50. The Iron Rule RAM model (`ds41_iq1m_tp3`) has no draft term; per coordinator UPDATE 46
no RAM knob is bent and no `layer_overhead_us` conversion is used. Arithmetic below is from bytes,
measured ISA instruction counts of the built objects and launch count.

## Measured baseline (card 1, work/cards/arms-v11.log; exact committed GU object 45eb329d...)
- Old `vj_dspark_v5_gu` + `vj_dspark_v5_down` + `k_gemv+k_route`, M=5 rows, one card's third:
  gate/up 67.15-67.40 us (real8uniq), down 45.96-47.75 us, router 19.38 us (gemv 14.09 + route 6.01).
- Old GU L2 traffic issue (MSHR bytes, weights + staged activations):
  routed 15 slots x 3.44 MB = 51.6 MB; shared 5 x 4.42 MB = 22.1 MB; staged activations
  480 WGs x 3.84 KB = 1.84 MB; total 75.5 MB in 67.2 us = 1.12 TB/s L2 effective.
- Old Down L2 traffic: routed 15 x 1.72 MB = 25.8 MB; shared 5 x 2.21 MB = 11.06 MB; routed
  activation staging 3200 WGs x 1.73 KB = 5.53 MB; shared activation loaded per row
  3200 WGs x 3.84 KB = 12.29 MB; total 54.7 MB in 46.3 us = 1.18 TB/s.
  (Same L2 ceiling as dspark FP32 GEMV 1.05-1.23 TB/s in INBOX.)

## Routes (counted from iq1s/work/dbench/in_code1 route0..2.bin, 288 windows, M=5,K=3)
- mean unique experts/window 8.09 (code), 7.66 (prose); histogram code: 4:5, 5:17, 6:28, 7:58,
  8:64, 9:56, 10:33, 11:18, 12:9.
- rows sharing one expert: 1:53.3%, 2:23.5%, 3:12.4%, 4:6.3%, 5:4.5%.
- pair-pass groups (max 2 rows per pass to keep LDS <= 9.6 KiB): 10.34 passes/window code
  (10.13 prose) versus 15 old row-slots.
   
## Down split design and forecast
- New owner kernel `vj_dspark_v5_down_owner`: grid (M*K+1=16, D/32=160) = 2560 WGs, 8 warps/WG
  each warp 4 output rows; WG handles a block of 32 output rows of one unique expert (or shared).
  Thread0 scans 15 ids, canonical owner writes active slot list in LDS; acts as one weight read for
  up to 5 active rows. LDS 5x32 Cmp4 (2.56 KB) + 5x32 F2H (1.28 KB) = 3.84 KB; <= 40 VGPR target.
  Routed weight bytes 8.09 x 1.72 = 13.9 MB (was 25.8; reserved experts still read only once per
  owner), shared 2.21 MB once (was 11.06), activation staging 15 routed slots x 160 tiles x
  576 B = 1.38 MB + shared 5 x 160 x 480 B = 0.38 MB (was 17.8 MB), raw dot scratch writes
  20 slots x 5120 x 4 B = 0.41 MB. Total owner kernel ~18.3 MB.
- Combine kernel (grid 5 x 5120 / 256 = 100 WGs) reads 0.41 MB scratch, writes 0.10 MB y, same FMA
  order slot0..2 then + shared. Total new L2 traffic ~19.0 MB at 1.18 TB/s = 16.1 us, plus one
  extra launch (~6 us measured k_quant launch class). Forecast 30 us for the Down pair of launches
  against 46.3 us baseline (-16 us/layer), refuted_if sequence parity fails bit-exactness or
  measured sequence > 43 us.
- Extra traffic variance for RG: a second pass is NOT needed for Down because LDS holds all 5
  activation rows (2.88 KB), unlike GU.

## GU split design and forecast
- Pair-pass owner kernel `vj_dspark_v5_gu_owner` (one launch): grid (M*K+1=16, inter/16=48) = 768
  WGs; 8 warps/WG, each warp 2 output rows; LDS 2x160 Cmp4 (5.12 KB) + 2x160 F2H (2.56 KB) =
  7.68 KB <= 9.6 KiB gate limit. Pair passes: 10.34 routed + 3 shared pair-passes per window.
  Routed weights 10.34 x 3.44 = 35.6 MB (was 51.6), shared 3 x 4.42 = 13.3 MB (was 22.1),
  activation staging 48 tiles x (15 routed + 5 shared) x 3.84 KB = 3.69 MB (was 1.84).
  Total ~52.6 MB; at 1.12 TB/s = 47 us. Raw SwiGLU scratch write/read = 5 x 4 x 768 x 4 B x2
  = 0.12 MB. Quant kernel (grid 60 WGs, reads 61 KB scratch, writes A4 eq/es/sq/ss) same
  `quant_v3<true>` arithmetic; one extra launch ~6 us. Forecast 55 us for the two-launch GU
  sequence against 67.2 us baseline (-12 us/layer), refuted_if parity differs or sequence > 63 us.
- Later if this works: split shared into its own 16 KB-LDS kernel (one weight read for all 5
  rows) and remove shared from pair passes, which would save another ~9 MB / 8 us; needs a CMake
  max-lds entry >9600, so separate step after measurement.

## CPU/ISA gates before card
- CPU bit-exact against `vj_dspark_v5_gu` (eq/es/sq/ss) and `vj_dspark_v5_down` (y) on real routes
  and synthetic shared-expert patterns.
- `tools/vj_strict_gate.py --max-vgpr 40 --max-lds 9600` and `iron_rule_compiler_gate.py` on the
  exact built object; no spills, no flat loads, no manual vmcnt waits.
- Card A/B in one run with old v5 objects, 150 ms rests, 3 layers x 96 anchors parity then timing.

## Model correction if refuted
If launches dominate or active WGs fall below occupancy target, record the sequence split and
rework launch count / tile size before another variant.
