# dsexp TRIALS

## 2026-12-24 round 1
- CPU ref decoder vs ggml (MEASURED): IQ2_S/IQ2_XXS/IQ3_XXS 64 blocks each, 0 bit mismatches.
- CPU host bounds proof (MEASURED): GU all formats/mixed pair hidden 1536/512 inter 17/9;
  ~83k..512k global range checks/case, no OOB; relL2 1.7e-7..6.2e-7 (IQ3 GU 6.17e-7).
- Static ISA (DERIVED, no card result yet): raw buffer WStream with non-uniform slot
  pointers emitted readfirstlane/cmp/saveexec waterfall per load (IQ2_S 41 rfl, 16 saveexec).
  Plain global loads remove it (575->533 total; IQ2_S loop 202->164 with v4 row map).
  Uniform SlotView via AS4 cptr + raw buffer GU (rpg interleaved) also removes waterfall
  (rfl3, saveex5; raw loop IQ2_S 164, IQ2XXS 146, IQ3 162, mixed169, tab174/162).
  Pin pairs: lgkmcnt waits 17->~4, IQ2_XXS loop 171->146/158. VGPR: v4 raw IQ2_S47,
  XXS42, IQ3 43, mixed48; gate-then-up IQ2_S40 (no spill), XXS47 (worse), IQ342.
- Pending: card arms job bench_r1_arms2 (12 arms, queued 22:46, --wait3600).

## 2026-12-24 round 1 card run bench_r1_arms2 (card 0, MEASURED)
Card 0 MI50, iters=40, bytes per layer card shard, read floor @840GB/s:
- IQ2_S gate+up 8.061MB floor9.60us; mixed IQ2_S gate + IQ3_XXS up 8.847MB floor10.53us.
- ARM0 raw-buffer old baseline: IQ2_S 56.27us (143.3GB/s, 17.1% floor); mixed 55.33us.
- ARM1 plain rpg8/down4: IQ2_S 39.06us (206.4GB/s); mixed 49.56us.
- ARM2 rpg4: 40.31; ARM4 rpg16: 40.03; ARM3 rpg12 FAILED correctness
  (worst rel 1.05e4; all others PASS; rpg12 dropped, cause not chased).
- ARM7 pin: 36.56us; ARM8 pin+fast down: 36.51us; mixed 45.71us.
- ARM9 v4 plain uniform SlotView+pin+interleaved rows: IQ2_S 33.98us (237.2GB/s,
  28.2% floor); mixed 44.13us.
- ARM10 v4 raw uniform descriptors+pin+fast down: IQ2_S 33.78us (238.6GB/s, 28.4%);
  mixed 44.21us -> best IQ2_S.
- ARM11 gate-then-up (VJ_HY41_GATE_THEN_UP, VGPR47->40): IQ2_S 49.76us (much worse,
  refutes occupancy-only forecast; global up load serialized). Mixed 47.29us (worse).
- Mixed correctness initially marked FAIL only because bench used per-row worst_rel
  threshold 3e-5 while near-cancelled rows reach 6.19e-5; CPU relL2 1.77e-7. Bench
  corrected to aggregate relL2 <=1e-6 and to continue across arms.
- Early exit on mixed FAIL skipped IQ2_XXS/IQ3_XXS/Down in this run; next job v5.

## 2026-12-24 round 1 v5 card run bench_r1_v5 (card 0, MEASURED, iters=60)
All correctness PASS relL2 <=5.14e-7. Floors @840GB/s: IQ2_S8.061MB=9.60us,
mixed8.847MB=10.53us, IQ2_XXS6.488MB=7.72us, IQ3_XXS GU9.634MB=11.47us, Down4.817MB=5.73us.
| arm | IQ2_S | mixed | IQ2_S tab | IQ2_XXS | XXS tab | IQ3 GU | Down |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw+pin | 33.65 | 44.15 | 68.81 | 38.83 | 60.32 | 51.90 | 41.80 |
| plain+pin | 33.86 | 44.05 | 68.73 | 38.84 | 60.34 | 51.70 | 41.67 |
| raw no pin | 62.28 | 46.12 | 68.65 | 43.87 | 60.42 | 51.59 | 42.14 |
| raw no pin+pref | 34.72 | 44.71 | 67.22 | 32.61 | 58.02 | 49.48 | 41.82 |
| raw pin+pref (best) | 32.57 | 42.78 | 67.25 | 29.92 | 58.42 | 49.49 | 41.85 |
Best GB/s/%floor: IQ2_S 247.5GB/s 29.5%; mixed 206.8 24.6%; IQ2_XXS 216.9 25.8%;
IQ3 GU 194.7 23.2%; Down 115.1 13.7%.
Conclusions: raw vs plain within noise for GU; pin is essential for IQ2_S/XXS
(IQ2_S 62.28 ->33.65 no pref, prefetch recovers no-pin to34.72; pin+pref best 32.57).
Table arms much slower (IQ2_S 67.25 vs32.57; XXS 58.42 vs29.92) despite static
similar instruction count; discard table decoders for speed. Down is 41.85us
against 5.73 floor (13.7%) despite only 101-inst loop; 7 layers *41.85=293us ties
IQ2_S 9 layers*32.57=293us as largest cost. Down next test prefetch/RPG v6.
Baseline old raw-buffer ARM0 earlier: IQ2_S56.27 ->32.57 (-42%); mixed55.33->42.78.

## 2026-12-24 round 2 v6 bench_r2_v6 (card 0, MEASURED, iters=60, all PASS relL2<=5.14e-7)
GU columns (IQ2_S/mixed/IQ2_XXS/IQ3_GU) same raw+pin (prefetch variant):
- arm0 prefetch+Down pref rpg4: 32.61/43.07/29.89/49.49; Down48.87 (prefetch loses)
- arm1 prefetch+Down pref rpg2: 32.55/43.02/29.94/49.53; Down60.13
- arm2 prefetch+Down pref rpg8: 32.56/42.85/29.90/49.61; Down40.50
- arm3 prefetch+Down no-pref rpg2: 32.55/42.84/29.87/49.49; Down53.54
- arm4 prefetch+Down no-pref rpg8: 32.57/42.95/29.92/49.60; Down39.92  <-- BEST Down
- arm5 peel prefetch no duplicate (source commit1df44fda) rpg4: IQ2_S33.27,
  mixed42.66, XXS30.13, IQ349.16-51.16; Down48.98. Peel branch adds ~0.7us GU.
- arm6 peel+IQ3_STREAM: mixed42.30, IQ3_GU51.32, Down48.59 (pref); VGPR lower
  (IQ3 GU55->48, mixed57->56, Down pref47->43) but no time win; discard stream.
- arm7 no-peel? peel+stream Down no-pref rpg4: Down41.72, IQ3 GU51.46.
- arm8 same rpg2: Down52.94.
Conclusion: GU default raw+pin+original duplicate prefetch; Down default no-prefetch rpg8 (39.92us,
120.7GB/s, 14.4% floor); prefetch Down hurts (VGPR39->43/44, occupancy 3->2 WGs/CU and
extra loads) and rpg2/4 worse (prologue amortization/occupancy). IQ3_STREAM off.
Real part1 blocks: 56 blocks 14336 elements bit-exact vs ggml (blk1 gate/up IQ2_XXS,
blk6/15 gate IQ2_S, blk15 up IQ3_XXS, blk16 gate IQ3_XXS, blk1 down IQ3_XXS).

## 2026-12-24 23:51 read-only diagnostic bench_ro1 (card0, MEASURED, iters80)
| format | same-address RO | linear contiguous RO | production best |
|---|---:|---:|---:|
| IQ2_S GU (8.061MB) | 14.99us (537.7GB/s) | 10.85us (742.8, 88.4% floor) | 32.57us |
| mixed GU (8.847) | 15.17 (583.3) | 11.67 (758.0, 90.2%) | 42.78 |
| IQ2_XXS GU (6.488) | 15.86 (409.1) | 9.18 (706.5, 84.1%) | 29.92 |
| IQ3_XXS GU (9.634) | 16.23 (593.7) | 12.46 (773.3, 92.1%) | 49.49 |
| IQ3_XXS Down (4.817) | 8.56 (562.7) | 7.27 (662.8, 78.9%) | 39.92 |
Read-only excludes LUT init/x split; still shows same-address loads are 1.6-2.5x slower
than contiguous streaming but only 15-16us, far below production 30-50us. Production cost
is arithmetic/waits, not cache-line bytes. Down static loop101 has 8 waits (5 lgkmcnt
serializing LDS batches); IQ3_STAGE=1 forces all 16 grid/sign words before XOR/dot:
Down loop101->96, waits8->4 (lgkmcnt5->1), VGPR39->45. v7 job queued.

## 2026-12-25 round 2 CPU proof + pending card job
- Branch b3d66488 adopts packed unit layout for small expert formats; proof hy41-dsexp-packed
  (PROVED baseline 870.7 -> 592.5 us/step, -278.2 us). CPU MEASURED (pack1_cpu.log): 7 objects
  VGPR 26..44, 0 spills, strict gate PASS; probe --cpu 56 grids PASS; ggml layout 0 differences;
  guarded emu and real part-1 blocks relL2 1.46e-7..2.62e-7 across XSCALE 1, 1e-5, 30.
- Card job hy41-dsexp-pack1 queued card0 00:50, arms c1/ro1/d1/dro1 for IQ2_S (dict opt-in),
  c1 IQ2_XXS GU, c1 IQ3_XXS GU/down. Forecast/refutation in proof.json; no card result yet.
  Open: if dict holds <27.71 and <37.2, switch it on for IQ2_S; if refuted, record and fall back.
- 00:55 pack1 FAILED job (rc=1) but partial MEASURED: IQ2_S dictionary AHEAD1 27.85 us at720 groups
  (relL2 2.6e-7; read-only dict 15.01 us at480 groups with CODE_VRAM+VRAM_KERNARG on); IQ3_XXS down
  AHEAD1 15.60 us at120 (relL2 1.6e-7). Manifest failure (only down18 listed in shared c1) refused
  gu22/gu16/gu18; label dro1 misclassified as computed caused WRONG. Fixed manifests/labels; cleaned
  proof commit 4d5e17b5; AHEAD=2 CPU proof pack2_cpu.log PASS (pack_all_cpu.log 54 PASS 0 FAIL).
  Clean rerun pack2 queued (id cee7a60d). Forecast correction pending clean run: dict observed 27.85
  vs 27.71 forecast (+0.5%), down 15.60 vs 16.94 better; no forecast credit until clean rc=0.
- 01:01 pack2 clean rc0 card0, all arms relL2<=2.6e-7. MEASURED IQ2_S GU: dict AHEAD1 28.04 us
  @288 vs non-dict 34.23 (RO 15.08 vs 23.26); AHEAD2 28.35/34.11. IQ2_XXS GU AHEAD1 26.98 @480
  (AHEAD2 27.68). IQ3_XXS GU AHEAD1 28.00 @288 (AHEAD2 28.08); down AHEAD2 15.73 @120 (AHEAD1
  16.30). Probe aggregate 581.37us vs baseline870.7 = -289.33us; original forecast -278.2 held
  overall (dict 27.71 and IQ3 GU 27.71 refuted individually by +0.33/+0.29; down/XXS better).
- AHEAD0 CPU proof (pack3_cpu.log, pack_all_cpu.log): VGPR 35-38 all 6-wave, strict PASS, guarded
  emu/real part1 <=2.62e-7. Pack3 card job (card2, id1779584a) tests AHEAD0 vs1/2 for all small
  formats in one process; pending.
- 01:09 pack3 clean rc0 card2, all PASS <=2.6e-7. AHEAD0 refuted all formats (IQ2_S dict
  29.70 vs27.79, non-dict45.48 vs34.19, IQ2_XXS29.83 vs27.10, IQ3_XXS GU30.47 vs27.63,
  down17.93 vs15.68); AHEAD2 within noise; retain AHEAD=1 everywhere. Final probe picks:
  IQ2_S dict 27.79-28.04 @gps18/45; IQ2_XXS 26.98-27.10 @gps30; IQ3_XXS GU27.63-28.00
  @gps45/18; down15.68-16.30 @120. Best probe aggregate over clean jobs: 7*15.68 +3*27.63
  +9*27.79 +5*26.98 = 575.30 us vs baseline870.7 (-295.4 us, forecast278.2 exceeded by17.2
  overall; no whole-step credit).

## 2026-12-25 01:33 tabg card run: VJ_HY_TAB_GLOBAL REFUTED
- card0 rc=0 (cards/tabg.log), controls vs macro same process, all exact (probe PASS).
  MEASURED us ctl -> tab: IQ4 GU 23.03->73.33, down14.32->38.03; IQ3_S GU27.77->49.47,
  down15.46->24.68; IQ3_XXS GU28.27->55.20, down15.89->27.94; IQ2_XXS GU27.54->58.11;
  IQ2_S dict28.18->54.13. Global read-only table loads are ~2x slower everywhere.
- Cause: each decode does 12-20 global loads instead of 2-14 LDS; uncoalesced table
  addresses hit L1/L2 latency and need 64-bit address VALU; VGPR rose to 43-54 and lowered
  occupancy. The forecast (-305.51 us; tables in global) is refuted: -200% actual. Dead end;
  never retry direct global table lookup. LDS copy/bank conflicts are NOT the dominant cost.
  Macro remains opt-in default off; controls stay on LDS.
- 01:3x unsched static check: VJ_HY_SCHED=0 built all 8 arms (no spills) but static hot
  region only minor wait changes (e.g. IQ3_XXS 13->12) and IQ3_S GU code 132->215 VALU;
  dropped before card. Macro reverted; no speed claim.

## 2026-12-25 01:4x round 3 ping-pong row loop static drop
- VJ_HY_PIPE1 (two-row ping-pong, no step clamp/extra fetch) built all 8 arms; static ISA lines/V/S per unit showed IQ4 83/45/27 ->79.5/48/20.5, IQ2_XXS 92.5/63.5/22 ->90.5/67/16.5, others flat/worse; IQ3_S spilled (private 16/24B, 3/5 VGPR spills). No card job. Reverted clean.

## 2026-12-25 02:0x round 4 lowreg40 card test pending
- VJ_HY_LOWREG with sched barriers + deferred scale arithmetic cut VGPR to <=40 (IQ4_XS 37/39, IQ3_XXS 38/40, IQ2_S dict39; 0 spills; strict PASS), six-wave occupancy same instructions. Proof hy41-expert-lowreg40 PROVED baseline1055.38 -> forecast838.64 (upper-bound 216.74us). CPU lowreg_cpu.log PASS39/FAIL0, real blocks <=2.47e-7. Card job id616a9111 queued; refuted if any arm slower than same-source control or aggregate<200us.

## 2026-12-25 02:07 lowreg40 card run REFUTED
- Clean card job lowreg rc=0 card0 cards/lowreg.log, 10 arms same process, all exact relL2<=2.6e-7. Controls vs lowreg (best grid each): IQ4 GU 22.98 vs 23.20 (+0.22), IQ4 down 14.55 vs 15.01 (+0.46), IQ3XXS GU 28.36 vs 28.30 (-0.06), IQ3XXS down 15.91 vs 16.44 (+0.53), IQ2S dict 27.97 vs 29.45 (+1.48). Forecast 1055.38->838.64 (-217us) REFUTED: aggregate worse; barriers in lowreg cost 1-5% while six-wave occupancy did not reduce time. Kernel is issue/instruction bound (probe time tracks static lines/eval ~83-103), not wave occupancy; remove macro 70450c54. Dead end: do not use sched barriers for occupancy.
## 2026-12-25 02:2x static-only experiments dropped before card
- Pair2 IP (VJ_HY_PAIR2, two rows/eval in one loop): all 8 built zero spills V51-59<=64, guarded emu built but static lines/eval rose +5.5-8% (IQ4 83->90, IQ3S97.5->106.5, IQ3X101->106.5, IQ2X92.5->99, IQ2S103->110) because compiler did not interleave the two eval table streams; dropped.
- STEP1 unconditional step/unrolled pingpong (VJ_HY_STEP1): all8 built zero spills V41-48 (IQ3S spills2/5 at V48, excluded); static lines/eval saved IQ4 GU -6.0% (83->78), IQ4 down -5.4%, IQ2XXS -9.7%, IQ3XXS -1.5%, IQ2S -1.9%, IQ3S worse. Weighted probe saving ~56us <200; dropped for card gate (bundle candidate only).
- Bigger instruction-bound cuts priced: NOSUM all-lane GU (remove sum16 5 + put branch3 = -8 lines/eval, ~89us weighted GU) + STEP1 ~56 + Down 4-lane NOSUM ~25 + branchless store ~10 = still <200 without layout/post rewrite; not built. Issue floor model restored: 103.5G wave64 instr/s (60 CU x1.725G) gives IQ4 GU issue19.7us vs memory15.9us, measured23.0us; instruction reduction is the lever.

## 2026-12-25 02:2x round 5 merge/handoff/mixed checks (CPU only)
- Merged hy41/kexp 54debed3 -> f37d0d91; packed kernel/ABI source unchanged from proven commits. `round5_cpu.log`: layout 0/3.58M weights differ vs ggml all 5 formats; probe packing+56 address grids PASS.
- Raw mixed L15 `GU fmt=22/18`: rebuilt current `hy41_test_dsexp_cpu`: PASS relL2 1.766e-7, 179396 guarded OOB checks, bad0 (`mixed_cpu_run.log`).
- Real L15 decode: `iq2s_gate_l15.bin` (22), `iq3xxs_up_l15.bin` (18), all 56 real blocks/14336 elements 0 bit mismatches vs ggml.
- Balance new mixed ABI (`pack_exp_gu_unit`/`exp_gu_off`): real L15 blocks packed bytes match separate GF/UF uniform packing exactly (0/1080), all 768 offsets in bounds/correct (`mixed_balance.log`). Handoff hashes/grids/switches sent to balance/work/INBOX.md.

## 2026-12-25 02:3x round 6 balance decoder real-block checks (CPU only)
- `work/check_balance_decoders.log`: direct LaneF/quant3 eval vs double on real part1 rows: IQ4_XS L30, IQ3_S L19, IQ2_S L6, IQ3_XXS L16, IQ2_XXS L1, mixed L15 gate22/up18, down L1 x=1/1e-5/30: 39/39 pass, rel mostly <=3.7e-7, one cancellation rel1.13e-6 abs4.05e-8. This is balance's fused decoder, not our packed kernel; reported precision/rounding rule caveat.

## 2026-12-25 02:4x round 7 down-format decoder checks (CPU only)
- Extended balance fused decoder real-block check to IQ4_XS down L20 and IQ3_S down L10: 46/46 PASS vs double, x scales 1/1e-5/30; term-L1-normalized error <=~1e-8; cancellation rows ref>0 abs7e-7 with per-ref rel up to2.1e-5. This tests balance's LaneF decoders, not ours; sent whole-vector tolerance recommendation + precision caveat.

## 2026-12-25 02:5x round 8 balance exp1 static gate check (CPU only)
- `work/round8_bal_gate.log`: 6/6 `*_48` fused HSACOs PASS strict gate (5-wave, VPR45-47, 0 scratch/spill); 7/7 40-VGPR builds FAIL scratch/private (spills 0-6, SCR48/64), including 21_21_23 SCR48 spill0. Reported exact values to balance. No speed/card claim.

## 2026-12-25 02:6x round 9 exp1 disassembly + recommendation (CPU only)
- `work/round9_bal_disasm.log`: all 12 balance exp1 fused HSACOs have 0 `v_mad_mix`/`v_fma_mix`, use `v_cvt_f32_f16` for d; static only, no speed claim. Recommended 5-wave clean `*_48` for first functional/card run; sequential-WG emulator cannot exercise cross-WG wait proof.
