# Lane dsexp NOTES (Hy4.1 small expert formats: IQ2_S, IQ2_XXS, IQ3_XXS) — 23:39

## State
- Source /srv/dev/projects/hy41-flash/dsexp/src branch hy41/dsexp, merged hy41/main 1b35cec6.
- Latest commits: 583ed532 (best measured defaults), 041c1167 (real block test),
  RO diag tools, bench fixes. Working tree clean.
- Defaults now measured best: GU raw buffer (VJ_HY41_GU_PLAIN=1 historical), PIN_PAIRS=1,
  GU_PREFETCH=1 (original duplicate last-row, which beat peel by ~0.7us); Down plain
  loads RPG=8 no prefetch; table arms optional off; IQ3_STREAM optional off; gate-then-up off.
- ABI: core/hy41_dsexp_abi.hpp, field-compatible with core/hy41_layout.hpp ExpertSlot (32B)
  and DS4.1 IqSlotDesc/IqGuM1F32Args/IqDownM1F32Args. GU: slots, x_f32[1536], ea_out[16][stride],
  hidden=1536, n_slots=16, ea_stride, clamp, abi; Down: slots, ea_f32, y_out, hidden, n_slots,
  add_to_out, ea_stride, abi. Slot: gate/up [512 rows, hidden 1536] row-major ggml blocks;
  down [hidden 1536, inter 512] contiguous column shard; inter; weight.
- Files: core/hy41_dsexp_abi.hpp, core/hy41_dsexp_ref.hpp, ops/vj_hy41_dsexp_row1.hip,
  tests/hy41_test_dsexp_ref.cpp, tests/hy41_test_dsexp_cpu.cpp, tests/hy41_test_real_blocks.cpp,
  tools/hy41_dsexp_bench.hip, tools/hy41_real_blocks.py, tools/hy41_dsexp_ro_bench.hip.

## Kernel
- GU 192 threads = 2 groups of 96 (6 blocks*16 lanes), interleaved rows row_base+group+2*i,
  RPG=8; grid x=ceil(inter/(2*RPG)), y=n_slots. 16 weights/lane, x split hi/lo FP16 stationary.
- Down 512 threads =16 slots*2 blocks*16 lanes, RPG=8, grid x=ceil(hidden/RPG); one tile
  barrier; first cur_n threads reduce 32 slot/block partials weighted. Plain loads.
- Decoders: IQ2_S selector LUT 5KB + 64-lane ds_bpermute dict; IQ2_XXS selector 1.5KB;
  IQ3_XXS grid half4 2KB + signs2KB. Table decoders (20KB/6KB) measured ~2x slower -> off.
- PIN_PAIRS pins 8 ds_bpermute pair lookups before dot (essential IQ2_S: 62.28 ->33.65us).
- GU_PREFETCH loads next row early (duplicate last) -> best IQ2_S32.57, XXS29.92, IQ3 49.49.
- VJ_HY41_GU_PLAIN=1 => raw-buffer resource WStreamT<false>; uniform SlotView via AS4 cptr
  + u32_uni row_base removes waterfall. Both raw/plain CPU host bounds checked.
- VJ_HY41_IQ3_STREAM low-VGPR decoder tried: VGPR IQ3 55->48, mixed57->56, Down pref47->43,
  but no time win (IQ3 GU51.3 vs49.5) -> off.
- VJ_HY41_DOWN_PREFETCH tried: VGPR39->43/44 loses occupancy; Down 48.87 (rpg4)/60.13(rpg2)/
  40.50(rpg8) vs no-pref rpg8 39.92 -> off.

## CPU proofs (all pass on current source, run23:36)
- ref decoder vs ggml: 49152 random/elements bit-exact IQ2_S/XXS/IQ3_XXS.
- real part1 blocks (VERIFIED-PART1, coordinator23:03, file72238177280 B): 56 blocks/14336
  elements bit-exact vs ggml (blk1 gate/up IQ2_XXS, blk6/15 gate IQ2_S, blk15 up IQ3_XXS,
  blk16 gate IQ3_XXS, blk1 down IQ3_XXS); confirms 98B IQ3_XXS and offsets.
- hy41_test_dsexp_cpu: GU all format pairs + table arms relL2 1.7e-7..6.2e-7; Down
  1.5e-7..1.9e-7; 80k..512k checked ranges/case no OOB. Current defaults clean.
- Note: no full VERIFIED yet (part2 Engram table downloading); VERIFIED-PART1 sufficient.

## Card MEASURED (card0 MI50, iters60; all correctness PASS relL2<=5.14e-7)
Floors @840GB/s: IQ2_S8.061MB=9.60us, mixed8.847=10.53, IQ2_XXS6.488=7.72,
IQ3_GU9.634=11.47, Down4.817=5.73.
- Best v5/v6 GU raw+pin+prefetch: IQ2_S32.55-32.61us (247GB/s,29.5% floor; baseline
  56.27 -> -42%), mixed42.78-43.07 (24.6%), IQ2_XXS29.87-29.94 (25.8%,217GB/s),
  IQ3_GU49.49-49.61 (23.2%,194GB/s).
- Down best no-prefetch RPG8 39.92us (120.7GB/s,14.4% floor); RPG4 41.72, RPG2 53.54;
  prefetch worse all RPG. Down 7*39.92=279us ties IQ2_S 9*32.6=293us largest.
- Old baseline raw-buffer no-pin no-pref: IQ2_S56.27, mixed55.33; pin essential.
- Gate-then-up VGPR40 49.76us refuted occupancy-only (serializes up loads) -> off.
- Table arms 67.25/58.42us -> discard for speed.

## Synth/ffn delivery
- ffn merged our branch to968b6e37 and set build flags best v5; our 583ed532 makes
  best v6 defaults automatic (Down RPG8, duplicate prefetch). Inbox notes sent to
  ffn, synth, core at23:36 with numbers and commit. Synth/src copy still older at20d5e308
  until synth merges our branch (asked in synth INBOX).

## RO diagnostic MEASURED 23:51 (cards/bench_ro1.log, card0, iters80)
same-address RO / linear contiguous RO / production best us:
IQ2_S GU 14.99/10.85/32.57; mixed 15.17/11.67/42.78; IQ2_XXS 15.86/9.18/29.92;
IQ3_XXS GU 16.23/12.46/49.49; IQ3 Down 8.56/7.27/39.92.
Linear streaming reaches 663-773GB/s (79-92% of 840 floor); field loads 409-594GB/s;
production adds 14-31us of arithmetic/waits, not cache-line bytes. Down loop101 had
5 lgkmcnt waits serializing LDS batches. IQ3_STAGE=1 (off default) stages 16 grid/sign
words before XOR/dot: Down loop96, waits4 (lgkm1), VGPR45. v7 job bench_r2_v7 queued
23:56 with stage1 rpg8/r4/r6 + control; results will land in work/cards/bench_r2_v7.log.

## Pending
- v7 card job was cancelled by queue event at00:15 (rc=1, no output); binaries
  /srv/dev-bulk/builds/hy41/dsexp/hy41_dsexp_bench_v7 and arm binaries are built and
  CPU-proven. Requeue later (dsexp name new, -d sentence) to compare IQ3_STAGE Down
  rpg8/4/6 vs control; if it wins make stage default and commit proof.
- NO blocking issue: best defaults committed and measured; real-part1 CPU check PASS.
- No new byte re-encodings (owner: 0.13GiB free per card). Keep packing separate from arithmetic.
- Full VERIFIED (part2) still pending; VERIFIED-PART1 real-block test passes.

## Commands
cd /srv/dev/projects/hy41-flash/dsexp/src
g++ -O2 -std=c++17 -I. tests/hy41_test_dsexp_cpu.cpp -o /srv/dev-bulk/builds/hy41/dsexp/hy41_test_dsexp_cpu && .../hy41_test_dsexp_cpu
hipcc -O2 -std=c++17 --offload-arch=gfx906 -I. tools/hy41_dsexp_bench.hip -o .../bench_default
hipcc ... tools/hy41_dsexp_ro_bench.hip -o .../hy41_dsexp_ro_bench
card.sh -d "plain sentence" -t 120 NAME -- wrapper 60
Reference real blocks: python3 -I tools/hy41_real_blocks.py <part1.gguf> work/tmp/realblocks 8;
link tests/hy41_test_real_blocks.cpp with libggml-base.a.

## 00:5x round 2 (packed small experts + IQ2_S dict)
- Merged main 680315fc (2fc898d1), adopted kexp packed-unit kernels/ABI/probe/layout check into our branch
  b3d66488 (Proof: hy41-dsexp-packed): ops/kernels/vj_hy41_exp_row1.hip, exp_abi, simd, q8_abi;
  tests/test_hy41_row1_emu.cpp, hy41_small_ref, emu; tools/hy41_exp_probe.cpp, exp_pair, layout_check;
  hsaco_gates entries for gu22/gu16/gu18/down18.
- Proof committed before card run: proofs/hy41-dsexp-packed/{proof.json,p.json,PROOF.md}.
  iron-rule prove PROVED baseline 870.7 -> forecast 592.5 us/step (-278.2 us):
  IQ3_XXS down 39.9->16.94 MEASURED (kexp pack5), GU 49.5->27.71 MEASURED, IQ2_XXS GU 29.9->28.28
  MEASURED, IQ2_S dict 32.6->27.71 DERIVED (4288 B LDS one table round vs 17968 B six rounds).
  Refute if arm > forecast, RO dict >16.94, relL2>1e-6; drop dict if not <27.71 or not faster than 37.2.
- CPU proof log work/pack1_cpu.log: strict gate all 7 built objects PASS, VGPR 26/40/42/44 (LDS
  4288/6192/6784/17968/4144), zero spills; probe --cpu 56 grids + packing exact PASS; layout check
  0/3.58M weights differ from ggml; guarded emu XSCALE 1/1e-5/30 relL2 <=2.62e-7; real part1
  blocks (18 experts first shard, XSCALE 1e-5) relL2 <=2.39e-7 incl dict and non-dict layer6.
- Built arms in /srv/dev-bulk/builds/hy41/dsexp/pack1/hs/{c1,ro1,d1,dro1}. Card job queued:
  `hy41-dsexp-pack1` (card 0, -p hy41-dsexp-packed, -t 180, VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1),
  arms: IQ2_S c1/d1/ro1/dro1, IQ2_XXS c1, IQ3_XXS GU/down c1. Log work/cards/pack1.log.
  While waiting: no second job; next inspect result, correct proof/TRIALS, hand packed switch to synth.
- Note: kexp pack_5 c1 measured without VJ_CODE_VRAM=1; our armed probe uses both VRAM switches.
- 00:55 pack1 ran rc=1 (invalid job, causes explained): shared c1 SHA256SUMS listed only down18 so
  c1 gu22/gu16/gu18 refused; label dro1 did not start with ro so probe treated read-only as WRONG.
  Arms that loaded were exact: IQ2_S dict d1 BEST 27.85 us at 720 groups (relL2 2.6e-7, 34% floor;
  AHEAD=1, VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1) vs forecast 27.71 (0.5% over); dict read-only (label
  misnamed) 15.01 us at 480 groups (64% floor, 537 GB/s); IQ2_S non-dict read-only ro1 23.63 us
  at 336 groups; IQ3_XXS down 15.60 us at 120 groups (37% floor) vs 16.94. Manifest fixed (all 4 c1 files listed)
  and label rod1; proof updated 4d5e17b5 (AHEAD=2 arms bundled, refuted_if corrected).
- AHEAD=2 arms built pack2: VGPR gu22 43, gu22d 45, gu16 42, gu18 42, down18 44; zero spills;
  pack2_cpu.log strict ALL PASS, guarded emu/real part1 <=2.39e-7; combined pack_all_cpu.log PASS.
  Clean card job pack2 queued 00:58 (id cee7a60d, card0, -p hy41-dsexp-packed -t180): arms AHEAD1
  c1/d1/ro1/rod1 gu22 + a2c1/a2d1, gu16 c1/a2, gu18 c1/a2, down18 c1/a2. Wait for result before
  handoff; synth step7 disabled IQ3_XXS units because 46/57 tokens differ over 66 steps despite
  equal-input relL2 2.105e-7; our small packed arm may show same drift class, mention in handoff.
- 01:01 clean pack2 (card0, rc=0, cards/pack2.log) MEASURED all arms exact <=2.6e-7:
  IQ2_S AHEAD1: dict d1 28.04 us @288 groups (34% floor; forecast27.71 refuted +0.33);
  non-dict c1 34.23 @288; RO dict rod1 15.08 @480 (64%), RO non-dict ro1 23.26 @336.
  AHEAD2: non-dict 34.11 @288, dict 28.35 @288. Best dict gain vs non-dict same job 6.19 us x9.
  IQ2_XXS AHEAD1 c1 26.98 @480 (beats 28.28 forecast; AHEAD2 27.68 @720).
  IQ3_XXS GU AHEAD1 c1 28.00 @288 (forecast27.71 +0.29; AHEAD2 28.08 @720).
  IQ3_XXS down AHEAD2 15.73 @120 (beats 15.60 forecast; AHEAD1 16.30).
  Best-measured probe aggregate 7*15.73+3*28+9*28.04+5*26.98=581.37 vs baseline870.7,
  probe gain289.33us (forecast278.2, better11.1us overall; dict/GU individual forecasts refuted).
- AHEAD0 CPU pack3: VGPR gu22 36, gu22d38, gu16 35, gu18 38, down18 38 (all <=40 6-wave vs
  AHEAD1/2 40-45); strict gate PASS; guarded emu/real part1 <=2.62e-7 (pack3_cpu.log); combined
  pack_all_cpu.log 74 PASS 0 FAIL. Proof commit 2bf327eb updates results and AHEAD0 question.
  Pack3 card job queued 01:08 card2 (id 1779584a, -p hy41-dsexp-packed -t180): arms
  AHEAD 1/2/0 for gu22 c1/d1, gu16 c1, gu18 c1, down18 c1 in one process. Wait; if AHEAD0
  beats AHEAD1/2 adopt per format; then hand packed switch + grids + dict to ffn/synth.
- 01:09 pack3 (card2, rc=0, cards/pack3.log) MEASURED all PASS <=2.6e-7. AHEAD0 REFUTED
  everywhere: IQ2_S dict 29.70 vs27.79 (non-dict45.48 vs34.19), IQ2_XXS29.83 vs27.10,
  IQ3_XXS GU30.47 vs27.63, down17.93 vs15.68. Occupancy (35-38 VGPR) does not offset lost
  lookahead. AHEAD2 within noise of AHEAD1 (dict27.99, XXS27.69, GU27.38, down15.75).
  KEEP AHEAD=1 for all formats; dictionary opt-in for IQ2_S; grid recommendations:
  IQ2_S dict gps18 (288 groups) / gps45 tie, IQ2_XXS gps30 (480), IQ3_XXS GU gps45 (720)
  and down120, IQ4_XS GU gps18 / down60, IQ3_S GU gps45 / down120, mixed layer15 dsexp raw.
- Handoff: ffn/synth INBOX messages written; merge kernel files from b3d66488 (exp_row1.hip
  with VJ_HY_IQ2_DICT, exp_abi, simd, q8_abi) and build default gu22 with -DVJ_HY_IQ2_DICT,
  all small packed AHEAD1, ffn_small_packed on. Whole-step pending synth paired test (synth
  step7 HOLD packed units for equal-input token drift; control required). Branch HEAD after
  proof updates; no source changes since b3d66488.
- Round 1 end: clean pack2+pack3 rc0; proof hy41-dsexp-packed committed; handoff written to ffn and synth INBOXs. TARGETS experts still OPEN (whole-step integration not yet done); not DONE. Next: synth paired whole-step test of packed small formats (dict IQ2_S, AHEAD1 all, format-specific grids) vs raw/current and control; then optimize remaining expert arithmetic/waits from whole-step MRI.

## 01:2x round 2: direct read-only table loads (VJ_HY_TAB_GLOBAL)
- Applied ffn correction and sent switch-local plan to synth/ffn (FfnShape.small_packed per arm; packed_gu(gf,uf); raw layer15; fused_weights units for uniform small formats; guard up_stride; memory estimate 5,363,466,240 B/card for all small packed synthetic A/B vs 2,003,828,736 B IQ3_XXS-only; production repack in place).
- Proof hy41-expert-tab-global committed 01bea4b0 before kernel: 1687.51 -> 1382.0 us/step forecast (-305.51 us) for direct global table loads on all 8 packed formats (no LDS table copy/barrier/table occupancy/bank conflicts; same bytes/ABI/arithmetic). p.json + PROOF.md; iron-rule PROVED; merge-gate shape.
- Kernel opt-in macro VJ_HY_TAB_GLOBAL in ops/kernels/vj_hy41_exp_row1.hip (default off); gate table adds small row1 entries + IQ4/IQ3 row1 stream and two tiled IQ3_S tabg symbols. Source commit 0fc8034e; probe host bounds check commit 92a902b2.
- CPU proof work/tab_cpu.log PASS 53 no FAIL: all 8 macro arms strict gate pass (gu23/down23 VPR43/45 stream; gu21 52/down21 54/gu18 48/down18 50/gu16 46/gu22 49 tiled <=64, 0 spills/scratch); table max-offset bounds PASS all formats; probe --cpu packing/address PASS; guarded emu XSCALE 1/1e-5/30 relL2 1.97e-7..2.62e-7 all 8; real part1 blocks 1.40e-7..2.47e-7 all 8.
- Card job hy41-dsexp-tabg queued 01:32 card0 id380ead71 (-p hy41-expert-tab-global -t180): 8 controls vs 8 macro arms interleaved by shape in one process; refuted if any macro slower than control or aggregate <200us. Wait; if wins hand off, else record dead end.
- 01:33 tabg rc=0 cards/tabg.log: VJ_HY_TAB_GLOBAL REFUTED ~2x slower all 8 shapes (controls
  IQ4 23.03/14.32, IQ3_S 27.77/15.46, IQ3_XXS 28.27/15.89, IQ2_XXS 27.54, IQ2_S 28.18 -> macro
  73.33/38.03, 49.47/24.68, 55.20/27.94, 58.11, 54.13 us). Global loads/latency/64-bit address
  VALU/VGPR outweigh LDS. Dead end; macro stays off/not promoted. Proof hy41-expert-tab-global
  refuted and recorded. Next: unsched (remove sched_barrier) CPU build/test.
- Unsched experiment (VJ_HY_SCHED=0 removing sched_barrier) built all 8 arms and emu
  binaries; static comparison showed no consistent wait/VALU reduction and IQ3_S GU
  swelled to 215 VALU in the hot region; dropped before any card job. Reverted kernel
  source and gate entries to pre-tabg state (commit 3ae79a3c); unsched artifacts stay
  only in /srv/dev-bulk/builds/hy41/dsexp/pack5 (not used).
- Round 2 state: hy41/dsexp HEAD 3ae79a3c (clean). Switch-local plan sent to ffn/synth.
  Refuted dead ends: VJ_HY_TAB_GLOBAL (2x slower all formats), AHEAD0 (slower all),
  AHEAD2 (noise), unsched static (dropped). Proven kernels unchanged: packed unit
  AHEAD1, IQ2_S dictionary; TARGETS experts still OPEN pending synth whole-step paired
  integration. CPU proof work/pack_all_cpu.log; card logs pack2, pack3 rc0; tabg refuted.

## 01:4x round 3: ping-pong row loop (VJ_HY_PIPE1) dropped on static check
- Tried replacing the clamped look-ahead step/loop with a two-row ping-pong loop (no overfetch, no step conditional, tail 1/2) under opt-in VJ_HY_PIPE1. All 8 shapes compiled; emulator binaries built.
- Static ISA per 16-weight unit (control -> pipe1, lines/V/S/waits): IQ4 GU 83/45/27/10 -> 79.5/48/20.5/10; IQ4 down 83/45/27/10 -> 79.5/48.5/20/10; IQ3_S GU 97.5/66/22.5/6 ->104/74/20.5/6.5 (VPR spills 3-5); IQ3_S down 97/66/22/5.5 ->102.5/74/19/6.5 (spills); IQ3_XXS GU 101/67.5/23.5/6.5 ->103.5/72.5/21/6; down 100.5/67.5/23/6 ->103/72.5/20.5/6; IQ2_XXS 92.5/63.5/22/5 ->90.5/67/16.5/4; IQ2_S dict 103/69/24/7.5 ->102/73/19/7.5. VALU rose 3-8/unit from extra pointer adds/row moves while lines stayed flat or rose and IQ3_S spilled; dropped before any card job (not >=200 us, no floor gap cut). Source and gate entries reverted clean; pack6 artifacts unused.
- Current proven state unchanged: packed small units AHEAD1 + IQ2_S dictionary; synth combo11 CPU preview +iq2/+units; TARGETS experts OPEN at 2086 us vs 808 (step10).

## 02:0x round 4: 40-VGPR six-wave scheduling (VJ_HY_LOWREG)
- Occupancy: strict gate threshold <=40 VGPR = 6 waves; controls IQ4 GU/down 43/45, IQ3_XXS GU/down 42/44, IQ2_S dict 42. Split table loads into groups with compiler sched barriers and defer scale arithmetic after dots. New objects: IQ4 37/39, IQ3_XXS 38/40, IQ2_S 39, all 0 spills/scratch, strict gate PASS; IQ2_XXS 37; IQ3_S attempt still spills 3/5 so excluded.
- Proof 4dc78dfb `proofs/hy41-expert-lowreg40`: 1055.38 -> 838.64 us forecast (-216.74 upper bound if six-wave occupancy removes all wait gap); source commit 973f5a22 `Proof: hy41-expert-lowreg40`, default off. CPU log `lowreg_cpu.log` PASS39 no FAIL: strict gate six objects, probe --cpu 56 grids/packing PASS, guarded emu XSCALE 1/1e-5/30 all 8 formats <=2.62e-7, real part1 1.40e-7..2.47e-7 all 8.
- Card job `hy41-dsexp-lowreg` queued 02:06 card0 id616a9111 (-p hy41-expert-lowreg40 -t180): 5 same-source controls vs lowreg arms interleaved by shape (10 arms in one process). Wait; if wins handoff lowreg flags; if refuted record barriers/occupancy rule.

## 02:1x round 4 card outcome: lowreg REFUTED, clean commit
- Card job lowreg rc0 card0 cards/lowreg.log: lowreg slower/equal all shapes (IQ4 GU22.98->23.20, down14.55->15.01, IQ3X down15.91->16.44, IQ2S27.97->29.45; IQ3X GU noise -0.06). Forecast217us refuted; occupancy6wave did not beat issue/instruction bound; sched barriers cost1-5%. Source macro dropped 70450c54, IQ4/IQ3 row1 gate entries kept; tree clean at 70450c54.
- Static-only dropped: PAIR2 (+6-8% lines/eval), STEP1 saved5-10% for most (~56us weighted, <200) but IQ3S spills; see TRIALS. No card run (gate >=200). No handoff needed (no winning change).
- Current proven packed state unchanged from e2494f4b defaults (AHEAD1, IQ2_S dict; best probe aggregate575us). TARGETS experts still OPEN 2043 vs808. Next structural must cut instruction count >15-20% across GU+Down or remove launches/whole-step integration loss; NOSUM GU+STEP1 alone priced ~145us under gate.

## 02:2x round 5: merge kexp, handoff to balance, mixed/real CPU checks
- Dictated merge `hy41/kexp` (54debed3) into hy41/dsexp: f37d0d91; resolved hsaco_gates/probe conflicts with kexp versions; packed exp_decoder/ABI files unchanged (0 diff vs previous commit). Source tree clean at f37d0d91.
- Coordinator 02:08 order: lane balance now owns ALL experts even-stream structure; dsexp builds kernels per format and verifies mixed L15/per-format real blocks. Sent complete handoff to `balance/work/INBOX.md`: flags (`AHEAD=1`, VGPR48, IQ2_S `-DVJ_HY_IQ2_DICT`), source files, 7 packed SHA256s (pack1/pack4), grids (GU 18/45/45/18/30 for IQ4/IQ3S/IQ3XXS/IQ2S/IQ2XXS; down 60/120/120), real CPU logs.
- Post-merge CPU proof `work/round5_cpu.log`: probe rebuilt gates1223, layout check 0 weights differ vs ggml for fmt 23/21/18/16/22 (nb2+nb12, 3.58M weights), probe `--cpu` packing exact + 56 grids PASS, FAIL 0.
- Mixed L15: current raw dsexp test rebuilt/run `work/mixed_cpu_run.log`: 11/11 PASS incl `GU fmt=22/18 relL2=1.766e-7 bad=0` guarded bounds; real block decode `hy41_test_real_blocks` 56 blocks/14336 elems 0 bit mismatches incl `iq2s_gate_l15`+`iq3xxs_up_l15`. Balance's new mixed packed ABI verified on real L15 blocks: `work/mixed_balance.log` 0/1080 bytes differ from separate halves, 0/768 field offsets bad. Sent to balance INBOX.
- `VJ_HY_LOWREG` round4 card refutation recorded earlier; macro removed. Pair2/STEP1 static only dropped (<200us forecast). No card jobs queued by dsexp this round. Experts TARGETS still OPEN 2043/808 in step11b (ownership now balance).

## 02:3x round 6: post-merge decoder checks for balance (CPU only)
- No new INBOX request beyond balance 02:18; verified balance untracked `vj_hy41_exp_fused` decoder path (`LaneF<23/21/22/18/16>`, `quant3` 3-plane int8) directly on real part-1 row blocks for all five formats + mixed L15 gate22/up18 + IQ3_XXS down L1, x scales 1/1e-5/30 (39 cases): all pass vs double, most rel <=3.7e-7, abs <=2.7e-6 at x30; one cancellation row IQ3_XXS up L15 x=1 rel=1.13e-6 abs=4.05e-8. Log `work/check_balance_decoders.log`, source `work/check_balance_decoders.cpp`.
- Also verified balance mixed packed ABI `pack_exp_gu_unit`/`exp_gu_off` against separate `pack_exp_unit` halves on real L15 gate22/up18 blocks: 0/1080 bytes differ, 0/768 field offsets bad (`mixed_balance.log`).
- Sent results + caveat to balance/work/INBOX.md: 3-plane int8 quantization changes precision/rounding (not just sum order) despite 1e-7 errors; owner price/approval required before production.
- Source tree remains clean at merge commit f37d0d91; no new card job (balance owns experts structure; no >=200us isolated variant).

## 02:4x round 7: extend balance decoder real checks to down formats
- Added real part-1 IQ4_XS down L20 and IQ3_S down L10 blocks (case231/case211 streams) to `check_balance_decoders.cpp`: 46/46 cases pass vs double across x=1/1e-5/30 (previous 5 formats GU + mixed L15 + IQ3_XXS down).
- Cancellation rows are normal for quantization: IQ3_S down L10 x=30 ref -0.0337 abs 7.06e-7 (rel to ref 2.09e-5), but error is only 5.07e-9 of sum|w*x|; IQ3_XXS up L15 x=1 similar. Told balance to use whole-vector relL2/abs tolerance, not per-row relative; 3-plane int8 precision/rounding still needs owner pricing.
- Commit 41440e4f updates `proofs/hy41-expert-decoder-checks/` with sources/logs; source tree clean.

## 02:5x round 8: static strict-gate check of balance fused exp1 objects (CPU only)
- Read `/srv/dev-bulk/builds/hy41/balance/exp1/mod` HSACOs and ran `vj_strict_gate.py --skip-manifest --max-vgpr 64` (`work/round8_bal_gate.log`): all six `*_48` variants PASS at 5-wave (VPR45-47, scratch0/spills0, LDS1808-5888 mixed7936); all seven 40-VGPR variants FAIL: 23_23_23 SCR64 spill4, 21_21_23 SCR48 (spill0 still scratch fails), 22_22_21 SCR48 spill6, 22_22_18 SCR48 spill4, 16_16_18 SCR48 spill3, 18_18_21 SCR48 spill6, 22_18_21 mixed SCR48 spill2. Sent exact failures to balance INBOX; they need remove spills for 6-wave or use clean 48-VGPR 5-wave.
- Commit `e8c...` (see git log) records log under `proofs/hy41-expert-decoder-checks/`. No card job from dsexp; balance owns fused experts stream and still building/validating.

## 02:6x round 9: exp1 fused disassembly check + recommendation
- Checked all 12 balance `exp1/mod` HSACOs: zero `v_mad_mix`/`v_fma_mix` (no FP16 flush via mix); `v_cvt_f32_f16` for d; log `work/round9_bal_disasm.log`.
- Told balance: use clean `*_48` (5-wave) objects for first functional/card pair; don't block on 40-VGPR spills (all 40 builds SCR48/64; lowreg showed 6-wave occupancy no win); CPU emulator `launch` is sequential-WG so cross-WG Phase1→wait proof needs a multi-WG scheduler or phase split.
- Commit updates proof folder; no card job from dsexp; TARGETS experts still OPEN 2043/808 under balance ownership.
