# Proof: `dspark-mp-transpose` — transposed main_proj layout, one X broadcast per 64-row block

Draft path has no sealed RAM-model draft term (UPDATE 46). No RAM-model claim;
arithmetic and measured inputs only. Default off behind `VJ_DSPARK_MP_T=1` until
the next card run measures it.

## Baseline (MEASURED)
- Ring-probe one-card 5-row commit: main_proj **334.1 us**, rms 15.0, 3x(wkv
  27.8 + kv_nr 9.9 + ring_put 7.5) = 485.0 us; `work/cards/ring-probe-2.log`.
- main_proj weight: 5120 x 15360 E4M3 = 78,643,200 B; scales 160 x 480 = 76,800 B
  (`pack.idx`; validate_pack checks `kMainProjBytes`/`rows`/`cols`).

## Root cause and change
The old R=4 column-lane kernel (1280 blocks) rereads the Q x 15360 x 4 B input X
in every 4-row block:
  X L2 traffic = (5120/4) * Q * 15360 * 4 = 393,216,000 B at Q=5;
  W 78,643,200 B + X 393.2 MB = 471.9 MB at measured ~1.41 TB/s = ~334 us.
New `vj_dspark_fp8_mp` (block 256 = 4 waves, grid rows/64 = 80 blocks):
- 64 consecutive lanes are 64 output rows; waves 0..3 split the 3840 four-column
  groups (960 each). Weight is transposed ONCE at load (host, ~25 ms for 78.6 MB)
  to `[64-row block][4-col group][64 lanes][4 bytes]`: each lane loads 4 bytes
  for its row at group g, 64 lanes = 256 contiguous B per wave (coalesced, NT).
- X is loaded as float4 broadcast (all lanes same address); each wave covers its
  quarter of columns, so X is read once per block: 80 * Q * 15360 * 4 = 24.58 MB
  at Q=5 (16x less); weights 78.64 MB read once. Sum four wave partials in LDS
  (4*64*5*4 = 5120 B, plus 256-float LUT 1024 B = 6144 B).
- Same FP32 values/scale boxes and no precision change; summation order changes
  within FP32 (parity vs FP64 reference relL2 1.64e-7/1.33e-7; card acceptance
  must confirm).
- Shape/scale bytes unchanged; Tp3Body VRAM bytes unchanged (same `ring_w`).

## Forecast (DERIVED, pending MEASURED)
- Weight HBM floor 78.64 MB / 840 GB/s = 93.6 us; X L2 24.6 MB / ~1.2 TB/s =
  ~20 us; 320 waves x ~34k instructions ~= 10.4M wave-instr ~= 26-50 us issue,
  overlapped. Forecast **145 us** at Q=5 (range 115-175 us), saving ~189 us per
  Q=5 main_proj call. At typical emitted-row Q=2-3 old ~167-223 us -> new
  ~100-120 us, saving ~60-100 us per commit call.
- Baseline 334.1 us -> forecast 145.0 us; refuted if measured Q=5 main_proj is
  > 200 us (saving <134 us), if tokens/acceptance regress, or if `SPEC-EQUAL`
  fails with the new layout.

## Gates and CPU checks (PASS)
- Strict gate: 3 kernels; `vj_dspark_fp8_mp` 38 VGPR / 26 SGPR / 6144 B LDS /
  0 spills / 4712 B text / flat 0 / mul32 10 (all before the hot loop: 2 per Q
  branch for block*ng and row-block*cols/32; no dequant-loop multiply) /
  PASS(<=40 6-wave); old gemv 39 VGPR/1344/12664, gemv2 24/1344/8512; module
  text 26216 B. CMake/build_tp3_hs LDS limit for fp8 raised 2048 -> 6144
  (64 KiB / 6144 allows 10 WGs/CU > 6-wave reg limit; no occupancy loss).
- Compiler gate `proofs/dspark-mp-transpose/compiler.json` (max_lds_bytes 6144,
  max_v_mul_lo_u32 10, 3 kernels, block 256): VERIFIED_1TO1.
- CPU parity `tests/test_dspark_fp8_cpu.cpp`: 64x256 and 128x256 Q=5 relL2
  1.64e-7/1.33e-7; active Q=1..4 rows bit-identical to Q=5, inactive rows
  untouched; old gemv tests 8.2e-8..8.35e-8; PASS.
- Full-shape transpose check: 78,643,200 B exact, 0 bad, 25.1 ms host load time.
- Mock device audit with `VJ_DSPARK_MP_T=1` (`work/body_card.new`, audit_head):
  launches `vj_dspark_fp8_mp` 456, vram bytes unchanged 2,296,360,960 /
  2,271,379,456, AUDIT PASS pointer_checks=54273 bad=0.
- CPU log: `dspark/work/cpu_mp.log`.

## Use
Card run needs env `VJ_DSPARK_MP_T=1` at load/commit; default off until proven.
Audit/log paths: `work/cpu_mp.log`; object `work/obj_mp/vj_dspark_fp8.hsaco`
sha256 `629e2fe59d989170bc86f9a6d07d1f8c2a4d51ee798d12c60dbf5d350c18ac24`.
