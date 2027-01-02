# START HERE (12-25 14:05, lane draft, Opus). Older sections below are history
- **Real draft model in the engine, MEASURED (cards/loop3.log, rc 0, slide): text bit-equal on tool, code, en; accepted of 3 = 1.97 / 2.10 / 1.70; draft step 2.35 to 2.39 ms, host list 0.38 to 0.41 ms.**
- Against the reference, 151 equal anchors: same token 150/148/146 per slot, 5 exceptions = the limit fixed before the run. Gap best minus second token (work/margin.log): a307 s2 0.045, a347 s2 0.199, a360 s1 0.467, a361 s3 0.068, a363 s3 0.274. a360 is NOT proven to be a close call.
- Host list: built and checked while the step before runs, only the token filled in afterwards (prepare/take, byte-equal in test_engine). Its time on a card is NOT measured yet.
- **Q8_0 draft weights: arm `best6+s4+r3+normv+normf+headp+q8`, engine option `--draft-q8 FILE` (loop3.sh / replay.sh: Q8=1). Plain products only; k_b, v_b, out_proj, vectors stay BF16.** Kernels vj_hy41_draft_q8.hip = ffn's rows_q8s body. CPU: tokens 3/3 and hidden relL2 1.2e-4 (short), 1.5e-5 (long) against a reference with the SAME Q8 weights (work/q8_ref.py). Against BF16 the short case (1 token of context, confidence 0.12) gives other tokens in slots 2 and 3: that is the weights. No card run yet.
- Verify loop @spec: own thresholds per row, slot limit fixed. CPU replay not passed yet (work/replay-spec.log); no card run before the coordinator's OK.
- Long waits: put `timeout` INSIDE sim.sh, else it counts the queue.

# Older start (12-25 11:55)
**Best draft step: arm `best6+s4+r3+normv+normf+headp`, MEASURED (cards/whole21.log, rc 0, one load, 41 alternating steps): 3228 -> 2264 us at position 1, 3942 -> 2709 at 2048.** Tokens equal the reference, cards equal, stored-row check whole21-verify.log.
- r3 = only rows 0 to 2 of the causal block; rows 2 to 4 possible (arms r2, r3, r4; ArmSw.rows, DraftBinding.rows). s4 fault of whole13 proven: counters in the reused area (control in realstep/s4_old_*.log gives its exact wrong tokens).
- hshare: REFUTED with 3 rows (+159 us at 2048, 0 short; the simulator said so). Drop it. s4 gives only 34 to 36 us (forecast was much more).
- NOT yet on the cards: lines + pickpar = NEW exchange between cards: run line to the coordinator first (RACE.md rule 3), together under 200 us, so bundle with more. One launch arg list differs: `+lines+pickpar`.
- Tools: realstep.sh build|img|run (whole step, real weights, CPU, 10 to 40 s a step), buildall.sh (everything in the right order), simset.sh/simsum.py (forecast from the launch list), whole21-verify.sh. Weight images /srv/ai/work/hy41-draft-img (2.1 GB, can be made again).
- Where the 2264 us are (card 0, short, stamped): 3-row products 980, base logits 352, exchange 247, tail products 189, norms 116, attention 164, heads 98, pick 69. Floor about 1075.
- NEXT (after 13:00, RACE.md): the verify step with k rows and the loop. First milestone proposed: draft step inside the engine after every plain step (real h, index, cache), so accepted lengths come from the cards for all texts and at 1200. Then a k-row step in lockstep by layer, replacing one-row launches by k-row kernels (ffn/work/NOTES.md handover).

# Lane draft: DFly2.1 draft step + address-checked whole-step program

## Where things are
- Weights: /srv/ai/work/hy4.1-flash-dfly2.1 (91 dfly tensors, BF16, sha256 = Hub oid). Target part 1:
  /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf (output.weight BF16, token_embd Q8_0).
- Specification: SPEC.md. Reference: src/tools/hy41_dfly_ref.py; input/reference builder src/tools/hy41_draft_inputs.py
  (kernel-faithful FP16 cache rounding; short = anchor pos 1 from en.hyg, greedy bonus argmax[0], 2 pools; long =
  pos 2048 with deterministic synthetic 2048-row cache, 514 pools).
- Build dir on the SK drive: /srv/dev-bulk/builds/hy41/draft (tp/mod = 7 hsaco modules + SHA256SUMS, tp/probe =
  tools/hy41_draft_block.cpp, tp/obj = kfd runtime objects, cases = short/long .dfin + .dfref).
- Build helper: work/buildblock.sh {gates,objects,probe,kernels LIST}; compiles go through ../../light.sh.
- CPU proofs: work/gpu-cpu.log (committed with proofs/hy41-draft-whole), work/addrcheck.log (26 lines, below).
- Card runs: work/cards/. whole1.log = crash of 01:02 (no timing). Cards are CLOSED for this lane by
  work/NO-CARDS (coordinator only removes it).

## What exists (branch hy41/draft, commit 3a3e8c2c + this fix)
- Whole three-card draft step program tools/hy41_draft_block.cpp: real draft weights streamed piecewise
  (stream_card in core/hy41_draft_load.hpp), target output matrix + token_embd from part 1, tiled FP16 sparse
  cache, 7 rows, 5 layers, logit correction 7 slots, confidence, picks. Arms in one load: plain (mm7/attn7/
  shared2), split attention (q/score/softmax/sum/value), split+mm8 (vj_hy41_draft_mm7w: 512 threads, 8 column
  waves, 64 VGPR, 14336 B LDS, 0 scratch).
- New kernels ops/kernels/vj_hy41_draft_ex.hip: vj_hy41_draft_ar (card-order sum through 16-byte uncached cells,
  19 VGPR 0 scratch), vj_hy41_draft_pick (8 VGPR, 0 scratch), vj_hy41_draft_embed (6 VGPR), vj_hy41_draft_copy (4).
  CPU proof tests/test_hy41_draft_ex_emu.cpp: sum/pick/embed/copy bit-exact, guard pages, timeout path PASS.
- Whole-step correctness on the card compares every arm's 7 tokens, confidences and hidden (relL2 <= 2e-5,
  conf <= 5e-5) against the CPU reference and requires all three cards bit-equal to each other.
- Legacy baseline attn7: 75 VGPR, 0 scratch, 64848 B LDS (one WG/CU); waiver in ops/kernels/hsaco_gates.txt
  (entry `vj_hy41_draft_attn7 tiled 80`), documented in PROOF.md.

## WHOLE10 MEASURED (05:20, cards/whole10.log, tokens checked 3/3 tail3 all cards, cards/PASS)
- short/long step_us: cur 4575.0/5474.0; best6 3880.7/4599.1; best6+tail3 3255.4/3975.5. tail3 saves 625.3/623.6 us; forecast 630 us saving held, abs forecast 4044 vs 3975.5 long.
- tail3 = first 3 decode slots only (last 4 slot launch groups skipped from first EmbedKA slot3; backbone all7 hidden unchanged); 383 launches/stamped+plain vs503; 127 kernels/card stamped.
- Strict stored-row VERIFY (work/verify_whole10.log): case0 cur1.558e-6 best61.222e-6 tail3(3)1.222e-6 conf<=4.089e-7; case1 cur2.752e-6 best62.034e-6 tail3(3)2.034e-6 conf<=5.778e-7 (tail3 1.685e-7) PASS 2e-5/5e-5.
- SLOTMEASURE stamp-based before_end_us card0: best6 full7 short 1015/845/678/508/340/170/0, long 1016/847/677/507/337/170/0; tail3 short 348/179/0, long 364/171/0 (slots0..2). First token handoff ~348-364us before tail3 end (raw stamps incl 1.28us/kernel stamp overhead remaining), ~1015us before full7 end.
- verifier --slots N added; tail3 dump verifies hidden all7 slots + tokens/conf first N.

## S4 SPLIT-COLUMN SIMULATOR (05:0x) + 3-SLOT / EARLY HANDOFF ANSWER (coordinator 04:55)
- S4: one WG per (64 rows, 1/4 columns), grid groups*4 (mlp gate/up 384 WGs), 4 column parts write partials summed order 0..3. CPU emulator relL2 <=1.92e-7 M7 / <=3.82e-7 M1 vs double (work/test_l13.log); strict gate VGPR62/32, LDS 7168/1024, 0 scratch.
- Simulator (work/sim_s4.log) mm7lS4 same 37.75MB shape: 54.42 us vs mm7l8p 64.50 us (-15.6%; arithm49%, local76%, loads13%, memory79%, 4 groups/unit). Maximum product save ~277 us (1770 -> ~1493) before reductions; 35 extra reduce launches ~120-175 us unless fused into consumers, so net ~100-270 us only. Not >=1000 alone.
- Refined ONE structural plan (next card run only for this bundle): A) three-slot draft step (k<=4 with bonus, slots0..2) saves 4/7 of fatal-tail measured 1105 us -> 632 us (COST per-slot 158: embed2.1+lc norms21+lc gate/up44+lc_down6.6+silu1.9+small ar8.5+head41+conf7.7+pick25); first3 hidden/tokens are unchanged because causal mask makes slots0..2 independent of slots3..6 (CPU M=3 vs M=7 proof still needed). B) S4 column-split products with reductions fused into norm/append/value/silu/ar/fuse and/or restricted to shapes with grid<=64 (77-260 us). C) lc hidden-half batch + precompute 3 hidden norm rows + fuse post/mlp norms/conf (~100-160 us). Forecast ESTIMATE 850-1050 us; simulator with values since 04:26 for each new kernel before card; no card run yet.
- FFN VERIFY-PLAN answers: 7 draft tokens per block (bonus + 7 rows); inputs from target: result_norm at a-1, bonus/argmax at a-1, target output BF16 + token_embd Q8_0, sparse cache rows/pools for layers 25,29,33,37,41 up to a-1, rope a..a+6; rollback main KV/cache/index/residual state to last accepted position and invalidate rejected suffix; accepted lengths measured on reference texts: 2.08/7 English, 3.05/7 code (ffn), first 3 by confidence.
- 3 slots vs 7: decode tail ~1105 us (158/slot) -> 3 slots ~474 us, saves ~632 us MEASURED-derived COST; products bytes same (~2% local gain analog r2), attention query loops M7->M3 estimate 100-250 us; whole step 3 slots ESTIMATE ~3150-3400 us short / ~3850-4100 long (not yet built/proved). First3 accepted quality unchanged if M3 causal proof passes; verify rows become bonus+3=4.
- Early handover: no per-slot stamps yet; lc loop sequential at ~158 us/slot, so slots 0/1/2 are known about 948/790/632 us before the end (ESTIMATE from COST tail; short and long same). Cost: pick kernel writes picked[slot] to a host-mapped status word/tag in the also spin-wait window (~0 us kernel, needs mapped BO and engine adapter); next bundle adds per-slot stamps to measure.

## WHOLE-STEP TABLE (whole9 best6+pf, card0, long pos2048; COST sum 4609 us vs MEASURED 4623)
floor = bytes / 842 GB/s; waiting is inside kernel times (ar/pick spin waits, barrier, launch gaps excluded).
| kernel | launches in series | us | weights MB | bytes MB | floor us | above floor (wait/not bytes) |
|---|---:|---:|---:|---:|---:|---:|
| mm7l8p | 20 | 1037.9 | 447.6 | 447.6 | 531.6 | 506.3 |
| ar | 17 | 501.8 | 0 | 4.03 | 4.8 | 497.0 (442 big PCIe sums + 60 small) |
| mm1l8 | 15 | 445.4 | 215.7 | 215.7 | 256.2 | 189.2 |
| shlds2 | 1 | 417.6 | 247.7 | 247.7 | 294.2 | 123.4 |
| norm | 37 | 408.3 | 0 | 6.86 | 8.2 | 400.2 (launch/latency; 14 lc norms ~150) |
| sum4 | 5 | 370.1 | 0 | 205.8 | 244.4 | 125.7 |
| score | 5 | 354.9 | 0 | 130.3 | 154.7 | 200.2 |
| mm7l | 5 | 287.4 | 86.5 | 86.5 | 102.7 | 184.6 |
| head | 7 | 286.9 | 72.3 | 75.6 | 89.8 | 197.0 |
| pick | 7 | 174.7 | 0 | 0.01 | 0.0 | 174.7 (spin wait for peers) |
| value | 5 | 82.7 | 14.4 | 14.4 | 17.1 | 65.6 |
| q | 5 | 70.4 | 10.8 | 10.8 | 12.8 | 57.6 |
| softmax | 5 | 56.6 | 0 | 3.17 | 3.8 | 52.9 |
| conf | 7 | 53.9 | 0.1 | 0.2 | 0.2 | 53.7 |
| silu/append/embed/copy/fuse | 32 | 60.5 | 0.06 | 1.8 | 2.1 | 58.4 |
| TOTAL | 167 | 4609.1 | 1095 | 1451 | 1722.8 | 2886 (HBM floor 1.72 ms; 1.55 target needs fewer bytes too) |

Only 39% of the 4.61 ms is card-memory bytes (1.72 ms floor); 2.89 ms is launches, latency and exchange. All three cards read 1095 MB weights per card though unique per card = 708 MB draft + 248 MB output;
lc gate/up 7x = 176 MB vs 25 unique (151 MB waste), lc_out 7x = 72 vs 10 (62 MB waste), and q_a/kv_a/eh_proj are replicated compute (q_a+kv_a 9.8 MB/card/layer, eh_proj 37.7 MB/card).

## STRUCTURAL PLAN v2 (one bundle, ESTIMATE ~1000-1100 us; next card run only after built + simulated)
1. Split low-grid BF16 products over columns per card with deterministic partials reduced inside the next consumer (no extra launch where possible: norm/append/value/silu/ar/fuse):
   current grids 32-96 groups (0.5-1.5 WG/CU) at 300-485 GB/s; 2-4x groups to ~190-380. Simulator validity checks before card: mm7l8p mlp gate/up (37.75 MB, 96 groups) 64.5 us, memory busy 66%, local 64%; r2 row-pair variant 63.1 us (memory 67%, local 35%) so local reads are not the limit; more groups are needed.
   Savings ESTIMATE 550-650 us (products 1770 -> ~1150; unique bytes floor 890).
2. Decode-tail restructure: batch hidden-half of lc gate/up for all 7 slots (M=7 read of 12.6 MB once; embed half stays per slot), pre-norm 7 lc hidden rows in one launch (14 norms 150 us -> ~80), split-input lc kernel; fuse post_norm+mlp_norm (5 layers, one launch each) and precompute lc hidden norms; fuse conf (54 us) into head/pick; vector row loads head3 already compiler-matched (no gain, dead).
   Savings ESTIMATE 250-320 us (bytes save ~90 MB floor 107; launch saves ~140).
3. Exchange: pack 4 values per 16B cell with one tag per 4 cells (or reduce-scatter/all-gather) to cut ar 442 us and tag traffic; pick remains 175 us spin until peer heads finish.
   Savings ESTIMATE 120-180 us.
Answers: replicated q_a/kv_a/eh_proj on all cards are not worth splitting: q_a+kv_a save 6.5 MB/card/layer ~8 us vs an exchange launch/wait ~10-44 us; eh_proj save 25 MB ~30 us vs one big sum 44 us. Independent launches worth sharing: two initial norms (~10), conf with head (~54), post+mlp norms (~50), append with norm(qa) (~20). Exchange is 501.8 us ar + 174.7 pick = 14.7% of the step (PCIe x8 6.85 GB/s bound).
SIMULATOR (04:26+ values, work/sim_*.log; one kernel harness tools/hy41_draft_sim.cpp): mm7l8p 37.75MB 64.5 us (mem66/local64); mm7l8 67.1; mm7l8r2 63.1 (mem67/local35); mm7r16 global-x 154.5 (loads55), LDS-staged 125.7 (barriers, all busy<37): REFUTED before card.

## FFN VERIFY PLAN INPUTS (for ffn/work/VERIFY-PLAN.md)
- Draft block emits 7 tokens per step (kMaxDrafts=7, kBlock=8 incl. anchor/bonus); verify rows are bonus + up to 7 drafts (2..8 rows).
- Inputs from main model: target result_norm hidden at anchor a-1, bonus token = argmax/sampled token at a-1, target output.weight (BF16) and token_embd.weight (Q8_0), sparse-cache rows/pool selections for layers 25,29,33,37,41 up to a-1, rope positions a..a+6. Draft uses its own 5-layer cache/scratch only.
- State to roll back: main model target KV/cache rows written for proposed positions a..a+6, sparse index selection/pools and any recurrent/residual state to the last accepted position; rejected suffix cache entries must be invalidated/ignored (no precision change).
- Accepted lengths on reference texts: NOT MEASURED (exact golden draft npy / draft_en still incomplete when checked; only forced rollout synthetic and golden anchor positions 0,1,16 exist).

## WHOLE9 MEASURED + VERIFY (04:30)
- short/long us: cur 4582/5467; best6 3972/4674; best6+pf 3909/4623. pf saves 63/51 us; forecast 4424 refuted.
- Strict stored-row VERIFY whole9 (work/verify_whole9.log, unchanged limits):
  case0 arms 0/1/2 hidden 1.558e-6 / 1.222e-6 / 1.222e-6, conf max 4.089e-7, tokens 7/7 PASS
  case1 arms 0/1/2 hidden 2.752e-6 / 2.034e-6 / 2.034e-6, conf max 1.159e-6, tokens 7/7 PASS
- Whole8 arms1/2 verified too (work/verify_whole8.log): hidden 1.222e-6 short, 2.034e-6 long, PASS.
- Verifier now runs under light.sh (480 MiB) using BigW chunked float64 row matmul; no heavy lock needed.
- Final best draft whole step MEASURED: 3909 us short / 4623 us long (target 1550 not reached yet).

## Stored-row VERIFY lines (coordinator rule: strict limit 2e-5/5e-5, run after every whole step)
- whole6 from my run (work/verify_whole6.log):
  VERIFY stored-rows case=0 arm=0 pos=1 tokens=7/7 hidden_relL2=1.558e-06 conf_max=3.747e-07 hidden_limit=2e-5 conf_limit=5e-5 PASS
  VERIFY stored-rows case=0 arm=4 pos=1 tokens=7/7 hidden_relL2=1.222e-06 conf_max=4.089e-07 hidden_limit=2e-5 conf_limit=5e-5 PASS
  VERIFY stored-rows case=1 arm=0 pos=2048 tokens=7/7 hidden_relL2=2.752e-06 conf_max=1.159e-06 hidden_limit=2e-5 conf_limit=5e-5 PASS
  VERIFY stored-rows case=1 arm=4 pos=2048 tokens=7/7 hidden_relL2=1.927e-06 conf_max=6.013e-07 hidden_limit=2e-5 conf_limit=5e-5 PASS
- Coordinator ran arms: cur 1.6e-6 short / 2.8e-6 at 2048; cur+sum3+shlds 1.6e-6 short, PASS.
- Program CHECK line now prints "tokens and cards equal, accuracy see verify" (not PASS).
- fpcheck (same rounding instructions): hy41_fp_check PASS for shlds2/shared2, mm7l/mm7, mm1l/mm1 (work/fpcheck.log).
- Failure exits (status 1): ar zeroes its values, pick writes picked[slot]=0 on every failure path (tests/test_hy41_draft_ex_emu.cpp PASS).

## Whole8 MEASURED (04:22, cards/whole8.log, tokens 7/7, cards equal)
- short/long us: cur 4582/5483; best6 (sum4+shlds2+mm7l8/mm1l8) 3979/4674; best6+head2 4615/5305.
- best6 saves 603/809 vs cur. head2 REFUTED (head2 430 vs head 288; pick 633 vs 174 single-thread scan of 4x parts).
- Long best6 COST: mm7l8 1137 (20 launches, 447.6MB, 394GB/s), mm7l 287 (cols2816), shlds2 433, sum4 371,
  ar 495, mm1l8 423, norm 413, score356, head288, pick174, value85, q70, softmax57.
- mm7l8 unroll4 disasm waits after each load (1 in flight); mm7l8p double buffer VGPR50 bit-identical CPU -> whole9 queued.
- whole8 stored-row VERIFY not run yet: heavy.sh busy with ref golden dump since 04:04; run after lock frees.

## Whole6 MEASURED (04:00, work/cards/whole6.log, tokens 7/7, cards bit-equal, strict verifier PASS)
- short/long step_us: cur 4569/5475; sum3 4574/5448; sum4 4564/5274; sum3+shlds 4243/5105;
  sum3+shlds+l8 3982/4844. All 5 arms tokens equal ref, cards equal.
- sum2 556 -> sum4 371 at long (sum3 532); shared2 760 -> shlds2 431 (585 GB/s);
  mm1l 643 -> mm1l8 416; mm7l stays ~1496 (mm7l8 covers cols%512 only, save65).
- Stored-row strict verifier (work/verify_whole6.log): hidden 1.22e-6..2.75e-6 <=2e-5,
  conf <=1.16e-6 <=5e-5 PASS. diag_short2 shows free-own 2.4e-4 is FP16 cache rounding.
- head2 built + CPU PASS (17 VGPR, 0 scratch); whole7 queued (~04:04) with arms cur / best6 / best6+head2.
- l8 unroll8 refuted by 8 B VGPR spill; unroll4 stays (mm7l8 45 VGPR).

## WHOLE3 MEASURED (02:07; rc=1 only on old hidden tolerance; tokens 7/7 all arms, cards bit-equal)
- case0 pos1: plain 7967, split 7323, split+mm8 6374, split+mm8+attn2 6401 us.
- case1 pos2048: plain 11271, split 8849, split+mm8 7912, split+mm8+attn2 7435 us.
- Long card0 breakdown (attn2): mm7w 2545, mm1 1341, shared2 768, head 288, score2 521, sum2 553, softmax 56,
  q 69, value 84, ar 542, pick 176, embed 16, norm 413, silu 23, conf 55, append 20, fuse 2.
- score2 REFUTED: 521 vs old score 355 (+166); old score+sum2 now arm set. sum2 saves 636.
- FP16-aware whole-step check now tokens exact + hidden<=5e-4 + conf<=2e-4 + cards bit-equal + cross-arm
  token equality; card.sh explain whole3 recorded.

## Whole4 queued (02:17, -p hy41-draft-prod-l): arms best3 / best3+oldscore /
best3+oldscore+mm1l / best3+oldscore+mm7l+mm1l; short+long, stamps, 4 arms. New LDS product kernels
mm7l/mm1l CPU-proved bit-identical to mm7/mm1, strict gate 63/32 VGPR 0 scratch.

## WHOLE2 PASS (01:59, coordinator-authorized one job, short case, --once)
- cards/whole2.log (rc=0): VA table printed for all three cards (distinct per-card arenas and inboxes);
  ADDRCHECK case=0 pos=1 arm=plain card=0/1/2: 443 launches / 1481 addresses PASS each; ALL cards=3
  launches=1329 addresses=4443 PASS. Loaded draft weights 0.66 GiB + output/token_embd 0.60 GiB per card
  in 6.09 s. `ONCE case=0 pos=1 status card0=0 card1=0 card2=0 PASS`; peak memory C [49, 46, 51] junction
  [50, 50, 54]. No fault, no timeout. work/NO-CARDS recreated right after it ended (coordinator only
  removes it); whole3 is NOT queued until the coordinator has read this log and reopened the cards.

## CRASH 2026-12-25 01:02 (whole1): cause and fix
- Symptom: whole1 (probe run) case 0, plain arm, check step. Card 0 finished all launches; cards 1 and 2
  stalled at their first launch (rptr 802 of 949, 782 of 929); kernel log named faults at 0x0 and 0x10517cd000.
- Cause: enqueue_step iterated card 0's DraftOp list (`p0.ops[j]`) and launched that same op on all three cards.
  Cards 1 and 2 therefore received card 0's buffer addresses. 0x10517cd000 is inside card 0's arena
  (base 0x1000000000, offset 0x517cd000 = inside arm plain card 0 scratch [0x513cd600, 0x517cd600]). On card 0 the
  addresses were mapped so it completed; on cards 1 and 2 they belonged to another card / were not mapped.
- Fix: core/hy41_draft_check.hpp builds the exact per-card launch list from progs[c].ops[j] (card c's own
  DraftProgram) and checks every kernel argument address of every launch on the host BEFORE enqueue: each
  required address must be nonzero and [p, p+extent) inside an allocation of THAT card; peer pointers
  (ar/pick tx/rx) only inside the inbox BO of the right card; optional null fields (add/sum_out/scale) allowed
  when the kernel guards them; a mismatch ends the process before any launch. tools/hy41_draft_block.cpp runs
  this check for all cases/arms/stamped+plain before the first kernel launch and again on every step, then
  enqueues exactly the checked plan. `card.sh explain whole1` recorded the cause/fix.
- CPU proof of the check and of the fix: tests/test_hy41_draft_addr.cpp (no GPU, realistic distinct per-card
  VAs 0x1000000000 + c*0x70000000) builds both cases x 3 arms x 3 cards x stamped/plain launch lists and
  checks all addresses; negative controls prove it rejects a card-0 list checked as card 1, a null dst and a
  foreign-card pointer. Log work/addrcheck.log (26 lines). The real probe also prints its own ADDRCHECK block
  with the real device VAs before its first launch (after cards reopen).

## READY-CARDS
Status: coordinator's 01:34 items done; fix and probe rebuilt; CPU address proof PASS for all three cards.
Coordinator opened the cards for ONE job: whole2 (--once, short case, plain arm). After it ends this lane
creates NO-CARDS again; whole3 is not queued until the coordinator has read whole2's log.

Answer on vj_hy41_draft_ar and vj_hy41_draft_pick wait limit: both kernels use a per-thread timeout of
5,000,000 ticks of s_memrealtime (~0.2 s at 25 MHz; ops/kernels/vj_hy41_draft_ex.hip). On expiry the thread
stores 1 into the card's status u32 (uncached store) and returns; there are no barriers in either kernel, so
every waiting thread leaves at its own 0.2 s bound (no thread can hold the group). Later collective launches
read status != 0 at entry and return at once; the host reads status after wait_idle and aborts the job before
reporting results.

1. Pool indices: core/hy41_draft_check.hpp now validates every uploaded pool index on the host against
   each card's cache capacity (pool < capacity/kPool, ascending, implied tile bytes inside the cache
   allocation; cache allocations cover capacity*KvRow*2 bytes; AttnDKA n_pools must equal the uploaded
   count; append anchor+M <= capacity). tools/hy41_draft_block.cpp also checks every pool value against
   each card's cache allocation in upload_case before uploading it. Negative tests: `pool[513]=514 outside
   cache capacity 514 pools` and null pool list both rejected (lines below).
2. `!s.rows % 64u` fixed to `s.rows % 64u` in core/hy41_draft_check.hpp.
3. `--once`: requires one --case/--ref, builds plain arm only, loads the weights, runs exactly one plain
   step on the three cards, reads all three status words, prints `ONCE case=0 pos=... status card0=0 card1=0
   card2=0 PASS` and exits (no timing, no reference comparison). This is the whole2 job:

  VJ_LANE=draft ../../card.sh -d "Runs one plain whole draft step on the three cards with real weights and reads the status words, the first check that the fixed launch lists do not fault." -c 0,1,2 -t 180 -m "fix: first one-step three-card draft run, plain arm, status words" whole2 -- \
    env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 /srv/dev-bulk/builds/hy41/draft/tp/probe \
    --mod /srv/dev-bulk/builds/hy41/draft/tp/mod \
    --part1 /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf \
    --weights /srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors \
    --once --case /srv/dev-bulk/builds/hy41/draft/cases/short.dfin --ref /srv/dev-bulk/builds/hy41/draft/cases/short.dfref

  After whole2 passes, the full timing job whole3 is the same command without --once, with both cases and
  `-p hy41-draft-arms` (arms plain / split / split+mm8 / split+mm8+attn2; proved for hy41-draft-arms):
  VJ_LANE=draft ../../card.sh -d "Times four ways to run the whole draft step with real weights at short and long context and checks every way against the CPU reference." -c 0,1,2 -t 180 -p hy41-draft-arms whole3 -- \
    env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 /srv/dev-bulk/builds/hy41/draft/tp/probe \
    --mod /srv/dev-bulk/builds/hy41/draft/tp/mod \
    --part1 /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf \
    --weights /srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors \
    --case /srv/dev-bulk/builds/hy41/draft/cases/short.dfin --ref /srv/dev-bulk/builds/hy41/draft/cases/short.dfref \
    --case /srv/dev-bulk/builds/hy41/draft/cases/long.dfin --ref /srv/dev-bulk/builds/hy41/draft/cases/long.dfref --steps 9

Address-check log (CPU, same code as the probe's pre-launch check; work/addrcheck.log, 4 arms incl split+mm8+attn2, stamps on every kernel):
```
VA w_va[0]=0x1000000000 out_va=0x102a408100 embd_va=0x1039048100 cache_va=0x1050868100 pools_va=0x10513b3500 inbox_va=0x1160000000
VA w_va[1]=0x1070000000 out_va=0x109a404100 embd_va=0x10a8fe4100 cache_va=0x10c0804100 pools_va=0x10c134f500 inbox_va=0x1160200000
VA w_va[2]=0x10e0000000 out_va=0x11093c4100 embd_va=0x1117fa4100 cache_va=0x112f7c4100 pools_va=0x113030f500 inbox_va=0x1160400000
ADDRCHECK case=0 pos=1 arm=plain card=0 launches=443 addresses=1481 PASS
ADDRCHECK case=0 pos=1 arm=plain card=1 launches=443 addresses=1481 PASS
ADDRCHECK case=0 pos=1 arm=plain card=2 launches=443 addresses=1481 PASS
ADDRCHECK case=0 pos=1 arm=split card=0 launches=503 addresses=1901 PASS
ADDRCHECK case=0 pos=1 arm=split card=1 launches=503 addresses=1901 PASS
ADDRCHECK case=0 pos=1 arm=split card=2 launches=503 addresses=1901 PASS
ADDRCHECK case=0 pos=1 arm=split+mm8 card=0 launches=503 addresses=1901 PASS
ADDRCHECK case=0 pos=1 arm=split+mm8 card=1 launches=503 addresses=1901 PASS
ADDRCHECK case=0 pos=1 arm=split+mm8 card=2 launches=503 addresses=1901 PASS
ADDRCHECK case=0 pos=1 arm=split+mm8+attn2 card=0 launches=503 addresses=1901 PASS
ADDRCHECK case=0 pos=1 arm=split+mm8+attn2 card=1 launches=503 addresses=1901 PASS
ADDRCHECK case=0 pos=1 arm=split+mm8+attn2 card=2 launches=503 addresses=1901 PASS
ADDRCHECK case=1 pos=2048 arm=plain card=0 launches=443 addresses=1481 PASS
ADDRCHECK case=1 pos=2048 arm=plain card=1 launches=443 addresses=1481 PASS
ADDRCHECK case=1 pos=2048 arm=plain card=2 launches=443 addresses=1481 PASS
ADDRCHECK case=1 pos=2048 arm=split card=0 launches=503 addresses=1901 PASS
ADDRCHECK case=1 pos=2048 arm=split card=1 launches=503 addresses=1901 PASS
ADDRCHECK case=1 pos=2048 arm=split card=2 launches=503 addresses=1901 PASS
ADDRCHECK case=1 pos=2048 arm=split+mm8 card=0 launches=503 addresses=1901 PASS
ADDRCHECK case=1 pos=2048 arm=split+mm8 card=1 launches=503 addresses=1901 PASS
ADDRCHECK case=1 pos=2048 arm=split+mm8 card=2 launches=503 addresses=1901 PASS
ADDRCHECK case=1 pos=2048 arm=split+mm8+attn2 card=0 launches=503 addresses=1901 PASS
ADDRCHECK case=1 pos=2048 arm=split+mm8+attn2 card=1 launches=503 addresses=1901 PASS
ADDRCHECK case=1 pos=2048 arm=split+mm8+attn2 card=2 launches=503 addresses=1901 PASS
ADDRCHECK ALL cards=3 launches=11712 addresses=43104 PASS
ADDRCHECK NEGATIVE cross-card card=1 PASS (rejected: norm x 0x1053460700+12288 is outside card allocations)
ADDRCHECK NEGATIVE null card=0 PASS (rejected: copy dst is address 0)
ADDRCHECK NEGATIVE foreign-card card=0 PASS (rejected: copy dst 0x10e0001000+86016 is outside card allocations)
ADDRCHECK NEGATIVE pool-index card=0 PASS (rejected: pool[513]=514 outside cache capacity 514 pools)
ADDRCHECK NEGATIVE null-pool-list card=0 PASS (rejected: pool list shape)
PASS draft address check: every launch argument address inside its card's allocations (both cases, 4 arms, stamped and plain lists)
```

## Attention rewrite on CPU (01:50, in arm split+mm8+attn2, not yet on cards)
- vj_hy41_draft_score2: nh*ceil(np/32) groups; q of the head (7x576 floats) staged in LDS 16128 B once per group (cuts q global rereads 64x); key load/convert and dot+shuffle order unchanged from score (CPU emu relL2 same 3.01e-7 family). 62 VGPR, 0 scratch.
- vj_hy41_draft_sum2: nh*16 groups; 32 latent dims per group, 8 pool stripes; one cache value serves all 7 queries (cuts 161.5 MB L2 traffic 7-fold), P read as float4, cache half4 only zeroed in the last partial pool; LDS 7168 B, 27 VGPR, 0 scratch. CPU emu split2 attention relL2 1.8e-7..3.0e-7 vs double (attention() sizes incl 263 and 2041 positions).
- Whole3 (after whole2) will time plain / split / split+mm8 / split+mm8+attn2 in one load; proof hy41-draft-whole still to be refreshed for the extra arm before queueing. Stamps now mark every actual kernel launch (copy, q, score/score2, softmax, sum/sum2, value, ...), so COST lines are per kernel per card.

## Joined loop PASS on CPU (01:57)
- tools: tests/test_hy41_draft_join.cpp (full plain 42-layer target step on the CPU emulator + draft propose/verify, forced slot-0 rejection and overwrite). MEASURED PASS: `PASS full CPU TP3 draft + 42-layer target, forced rejection and overwrite (synthetic)`, elapsed 918.88 s, maxrss 145492 KiB (work/join_full.log). Target row outputs: pos0 id17->80577, pos1 id80577->0, pos2 id80577->0, pos2 id0->80577. Confirms the draft/check loop against the real 42-layer target path; arithmetic was synthetic zero-branch as before (not a real-weight accuracy claim).

## Next after whole2 returns
1. Read MEASURED arm times and COST lines; write into TRIALS.md (forecast 9839 us vs reference).
2. Rank gaps: products (mm7/mm8 vs 840 GB/s), attention (split vs cache rereads), exchange (sums over 86 KB),
   small ops. Attention T4 notes: sum rereads every pool per query; next structure shares values across 7 rows.
3. Joined loop with core's target step on the CPU emulator: tests/test_hy41_draft_join.cpp full run (long,
   heavy.sh); draft_en npy golden appeared only partially during this session (watch download/golden).
4. No DONE until TARGETS.md lists the draft step REACHED with a whole-step measurement at short and long context.

## WHOLE11 + ar2 REFUTED (05:32)
- short/long us: cur4610.4/5483.4; best6+tail3 3263.3/3966.0; +ar2 3283.3/4002.3. Wave-split ar2 slower +20/+36 -> refuted; old ar stays.
- Verifier --slots 3 on tail3 dumps PASS (work/verify_whole11.log): same hidden/conf as whole10.
- Chain table/full127 list added in NOTES and work/CHAIN.md; longest chain 3117/3809 us long/short; independent slack max195.5us; host wall excess230us. New simulator version 05:31: repeat base/new before compare.
## CHAIN OF THE 127 REAL LAUNCHES (whole10 best6+tail3, card0, long pos2048)
The address check counts 383 = 127 plain + (127 launches + 2 stamps)*? Let's be exact: plain plan 127 launches; stamped plan inserts a stamp before and after each launch => 2*127+2 =256 entries; 127+256=383. The real step has 127 launches (not383); full7 had 167 (503 address entries). CRT/waits list full file work/CHAIN.md; table below (index name waits-for-index, us).
- Longest dependent chain (unlimited-width launch DAG, weighted by stamped COST): **3808.8 us long / 3117.0 us short**; sum of all 127 kernel times 4004.3 long (3284.3 short); measured step 3975.5 long. Sum minus chain = 195.5 us of work not on the critical chain (independent branch slack; fusing independent launches can recover at most that, or launch gaps).
- Critical chain length 3809 us means independent-launch fusion alone cannot save 800 us; chain itself must shrink. Host wall excess above card time ~230 us (4205.8 wall vs 3975.5 card).
## ACCEPTED LENGTHS CONFIRMATION (coordinator 05:20)
- Tail3 does not change any kernel for slots 0..2: same launch prefix, card job whole10 verifies first3 tokens 3/3 and cross-arm tokens equal to cur on short pos1 and long pos2048 real inputs; backbones all7 rows bit-same.
- ffn VERIFY-PLAN measured reference texts (draft_en/draft_code, 294 anchors each, exact FP32 CPU reference checked against draft_step): slot match prob first3 [0.745,0.517,0.316] en and [0.823,0.622,0.503] code; mean accepted of7 2.08/3.05; tokens per round k=4 (bonus+3 drafts) 2.41/2.76. Tail3 output prefixes are identical to cur/best6, so accepted lengths of first3 drafts and k<=4 verify hit rate equal cur; no gain in accepted length can come from slots3..6 because first3 conditioning is unchanged.
- Whole-step reference text accepted lengths from card cur/tail3 on reference anchors: first3 tokens identical by prefix; reference table above stands for both arms.

## FULL 127-LAUNCH WAITS-FOR LIST (whole10 best6+tail3, long card0; work/CHAIN.md)
Each line: index kernel waits-for [producer indices] us start end (earliest DAG schedule, unrestricted width).

- Independent branches: initial norms (1,2) then eh_proj; per layer norm(qa) branch vs append branch (meet at score); per layer value needs sum4+gate; tail norm hidden vs embed; head vs conf (meet only at pick? both feed different; conf doesn't feed pick! Wait pick waits head only; conf independent entirely of head/pick but output checked; fuse/parallel).
- S4 column-split simulator: mm7lS4 54.4 us vs m7l8p64.5 (memory79 local76), products gross save277 before reductions; this shapes next plan.
Whole draft step best6+tail3 case1 long, card0: 127 real launches (383 address-check counts = 127 plain + 256 stamped incl stamp kernels; 120 fewer than full7). waits = producer launch index:name; earliest start/end on unlimited-width DAG, us.
  0 copy       waits[-] us=2.2 start=0 end=2
  1 norm       waits[0:copy] us=10.7 start=2 end=13
  2 norm       waits[-] us=12.2 start=0 end=12
  3 mm1l8      waits[1:norm,2:norm] us=57.1 start=13 end=70
  4 fuse       waits[0:copy,1:norm,3:mm1l8] us=2.1 start=70 end=72
  5 norm       waits[4:fuse] us=12.5 start=72 end=85
  6 mm7l8p     waits[5:norm] us=68.5 start=85 end=153
  7 norm       waits[6:mm7l8p] us=5.1 start=153 end=158
  8 mm7l8p     waits[7:norm] us=20.3 start=158 end=179
  9 append     waits[5:norm] us=3.8 start=85 end=88
 10 q          waits[8:mm7l8p] us=14.2 start=179 end=193
 11 score      waits[9:append,10:q] us=71.0 start=193 end=264
 12 softmax    waits[11:score] us=11.4 start=264 end=275
 13 sum4       waits[9:append,12:softmax] us=73.8 start=275 end=349
 14 value      waits[6:mm7l8p,13:sum4] us=17.3 start=349 end=366
 15 mm7l       waits[14:value] us=60.6 start=366 end=427
 16 ar         waits[15:mm7l] us=46.9 start=427 end=474
 17 norm       waits[16:ar] us=9.4 start=474 end=483
 18 norm       waits[5:norm,17:norm] us=14.6 start=483 end=498
 19 mm7l8p     waits[18:norm] us=74.7 start=498 end=572
 20 silu       waits[19:mm7l8p] us=2.4 start=572 end=575
 21 mm7l8p     waits[20:silu] us=46.1 start=575 end=621
 22 ar         waits[21:mm7l8p] us=43.2 start=621 end=664
 23 norm       waits[18:norm,22:ar] us=15.5 start=664 end=680
 24 mm7l8p     waits[23:norm] us=65.3 start=680 end=745
 25 norm       waits[24:mm7l8p] us=5.1 start=745 end=750
 26 mm7l8p     waits[25:norm] us=20.8 start=750 end=771
 27 append     waits[23:norm] us=3.8 start=680 end=684
 28 q          waits[26:mm7l8p] us=13.9 start=771 end=785
 29 score      waits[27:append,28:q] us=71.2 start=785 end=856
 30 softmax    waits[29:score] us=11.5 start=856 end=868
 31 sum4       waits[27:append,30:softmax] us=73.9 start=868 end=941
 32 value      waits[24:mm7l8p,31:sum4] us=16.6 start=941 end=958
 33 mm7l       waits[32:value] us=57.0 start=958 end=1015
 34 ar         waits[33:mm7l] us=46.9 start=1015 end=1062
 35 norm       waits[34:ar] us=9.9 start=1062 end=1072
 36 norm       waits[23:norm,35:norm] us=14.7 start=1072 end=1087
 37 mm7l8p     waits[36:norm] us=74.7 start=1087 end=1161
 38 silu       waits[37:mm7l8p] us=2.2 start=1161 end=1164
 39 mm7l8p     waits[38:silu] us=46.2 start=1164 end=1210
 40 ar         waits[39:mm7l8p] us=40.5 start=1210 end=1250
 41 norm       waits[36:norm,40:ar] us=15.4 start=1250 end=1266
 42 mm7l8p     waits[41:norm] us=65.6 start=1266 end=1331
 43 norm       waits[42:mm7l8p] us=4.8 start=1331 end=1336
 44 mm7l8p     waits[43:norm] us=19.8 start=1336 end=1356
 45 append     waits[41:norm] us=3.8 start=1266 end=1269
 46 q          waits[44:mm7l8p] us=14.2 start=1356 end=1370
 47 score      waits[45:append,46:q] us=71.7 start=1370 end=1442
 48 softmax    waits[47:score] us=11.4 start=1442 end=1453
 49 sum4       waits[45:append,48:softmax] us=74.2 start=1453 end=1527
 50 value      waits[42:mm7l8p,49:sum4] us=16.6 start=1527 end=1544
 51 mm7l       waits[50:value] us=56.3 start=1544 end=1600
 52 ar         waits[51:mm7l] us=48.6 start=1600 end=1649
 53 norm       waits[52:ar] us=9.8 start=1649 end=1659
 54 norm       waits[41:norm,53:norm] us=14.7 start=1659 end=1673
 55 mm7l8p     waits[54:norm] us=74.6 start=1673 end=1748
 56 silu       waits[55:mm7l8p] us=2.2 start=1748 end=1750
 57 mm7l8p     waits[56:silu] us=47.2 start=1750 end=1797
 58 ar         waits[57:mm7l8p] us=40.0 start=1797 end=1837
 59 norm       waits[54:norm,58:ar] us=15.5 start=1837 end=1853
 60 mm7l8p     waits[59:norm] us=66.7 start=1853 end=1920
 61 norm       waits[60:mm7l8p] us=4.8 start=1920 end=1924
 62 mm7l8p     waits[61:norm] us=20.0 start=1924 end=1944
 63 append     waits[59:norm] us=4.0 start=1853 end=1857
 64 q          waits[62:mm7l8p] us=14.1 start=1944 end=1959
 65 score      waits[63:append,64:q] us=71.2 start=1959 end=2030
 66 softmax    waits[65:score] us=11.7 start=2030 end=2041
 67 sum4       waits[63:append,66:softmax] us=73.6 start=2041 end=2115
 68 value      waits[60:mm7l8p,67:sum4] us=16.8 start=2115 end=2132
 69 mm7l       waits[68:value] us=56.5 start=2132 end=2188
 70 ar         waits[69:mm7l] us=45.3 start=2188 end=2234
 71 norm       waits[70:ar] us=9.9 start=2234 end=2244
 72 norm       waits[59:norm,71:norm] us=14.6 start=2244 end=2258
 73 mm7l8p     waits[72:norm] us=77.3 start=2258 end=2335
 74 silu       waits[73:mm7l8p] us=2.2 start=2335 end=2338
 75 mm7l8p     waits[74:silu] us=46.2 start=2338 end=2384
 76 ar         waits[75:mm7l8p] us=48.5 start=2384 end=2432
 77 norm       waits[72:norm,76:ar] us=15.4 start=2432 end=2448
 78 mm7l8p     waits[77:norm] us=66.7 start=2448 end=2514
 79 norm       waits[78:mm7l8p] us=5.0 start=2514 end=2519
 80 mm7l8p     waits[79:norm] us=20.2 start=2519 end=2540
 81 append     waits[77:norm] us=3.8 start=2448 end=2452
 82 q          waits[80:mm7l8p] us=13.8 start=2540 end=2553
 83 score      waits[81:append,82:q] us=71.0 start=2553 end=2624
 84 softmax    waits[83:score] us=11.5 start=2624 end=2636
 85 sum4       waits[81:append,84:softmax] us=73.9 start=2636 end=2710
 86 value      waits[78:mm7l8p,85:sum4] us=16.6 start=2710 end=2726
 87 mm7l       waits[86:value] us=56.6 start=2726 end=2783
 88 ar         waits[87:mm7l] us=46.4 start=2783 end=2829
 89 norm       waits[88:ar] us=9.9 start=2829 end=2839
 90 norm       waits[77:norm,89:norm] us=14.7 start=2839 end=2854
 91 mm7l8p     waits[90:norm] us=73.9 start=2854 end=2928
 92 silu       waits[91:mm7l8p] us=2.2 start=2928 end=2930
 93 mm7l8p     waits[92:silu] us=45.9 start=2930 end=2976
 94 ar         waits[93:mm7l8p] us=42.1 start=2976 end=3018
 95 norm       waits[90:norm,94:ar] us=15.2 start=3018 end=3033
 96 shlds2     waits[95:norm] us=407.0 start=3033 end=3440
 97 embed      waits[-] us=2.2 start=0 end=2
 98 norm       waits[95:norm] us=12.0 start=3033 end=3045
 99 norm       waits[97:embed] us=9.8 start=2 end=12
100 mm1l8      waits[98:norm,99:norm] us=49.4 start=3045 end=3095
101 silu       waits[100:mm1l8] us=1.6 start=3095 end=3096
102 mm1l8      waits[101:silu] us=7.0 start=3096 end=3104
103 ar         waits[102:mm1l8] us=34.2 start=3104 end=3138
104 head       waits[96:shlds2,103:ar] us=40.6 start=3440 end=3481
105 conf       waits[95:norm,103:ar] us=8.0 start=3138 end=3146
106 pick       waits[104:head] us=25.6 start=3481 end=3507
107 embed      waits[106:pick] us=2.2 start=3507 end=3509
108 norm       waits[95:norm] us=11.8 start=3033 end=3045
109 norm       waits[107:embed] us=10.4 start=3509 end=3519
110 mm1l8      waits[108:norm,109:norm] us=45.1 start=3519 end=3564
111 silu       waits[110:mm1l8] us=1.8 start=3564 end=3566
112 mm1l8      waits[111:silu] us=6.7 start=3566 end=3573
113 ar         waits[112:mm1l8] us=28.0 start=3573 end=3601
114 head       waits[96:shlds2,113:ar] us=41.4 start=3601 end=3642
115 conf       waits[95:norm,113:ar] us=7.8 start=3601 end=3609
116 pick       waits[114:head] us=26.2 start=3642 end=3669
117 embed      waits[116:pick] us=2.2 start=3669 end=3671
118 norm       waits[95:norm] us=12.0 start=3033 end=3045
119 norm       waits[117:embed] us=10.4 start=3671 end=3681
120 mm1l8      waits[118:norm,119:norm] us=44.0 start=3681 end=3725
121 silu       waits[120:mm1l8] us=1.9 start=3725 end=3727
122 mm1l8      waits[121:silu] us=7.0 start=3727 end=3734
123 ar         waits[122:mm1l8] us=8.6 start=3734 end=3743
124 head       waits[96:shlds2,123:ar] us=41.6 start=3743 end=3784
125 conf       waits[95:norm,123:ar] us=8.0 start=3743 end=3751
126 pick       waits[124:head] us=24.3 start=3784 end=3809


## CHAIN SUMS AND NEXT BUNDLE FORECAST (coordinator 05:32; no card job until this is here)
(1) Dependency list (whole10 best6+tail3 card0; full 127 index waits table in work/CHAIN.md):
- longest chain length: **3117.0 us short / 3808.8 us long**; path has 109 launches (18 launches off-path, slack 167.0 us short / 195.5 us long).
- sum of launch pay on path: 109 x 2.9 us = **316.1 us** (kernel_model: two launches 5.83 us/layer; if 1.6 us/launch used as GAPS count, 174.4 us). This is inside the measured kernel/lane cost, not added above COST; stamped kernel sum along path =3117.0.
- sum of reading on path at 862 GB/s: bytes on path (max of weights/bytes per COST) **941.26 MB short -> 1091.9 us**, **1279.18 MB long -> 1484.0 us**; weights only 926.69 MB ->1075.0 us (short). Short path kernel breakdown top: mm7l8p1040.8 (floor519.3), ar487.7 (exchange), shlds2 418.4 (floor287.4), mm7l287.8 (floor100.4), norm267.2 (floor7.2), mm1l8 156.6 (floor102.8), head123.7 (floor37.6), value81.3, q69.6, score39.8, pick75.4, sum4 22.2, softmax21.9, silu15.0, embed/pick/fuse small.
- sum of exchange on path: 12 ar + 3 pick = **563.0 us** (ar487.7 + pick75.4); payload formula 4.02 MB /862 =4.7 us, so 558 us is exchange wait/transfer/latency (10 big ar ~33-45 us each PCIe x8 bound +2 small lc ar +3 pick peer wait).
- residual along path =3117.0 -316.1(launch) -1091.9(read floor) -563.0(exchange kernel time) = **1145.9 us** (product/norm/attention compute, LDS, reductions, barriers, peer waits).

(2) ONE bundle forecast along short chain, new simulator version 8a40d2d72d96 (repeated base+new, sim_newver logs):
- A. S4 split-column products with deterministic partials fused into consumers (norm/append/value/silu/ar/fuse): product chain mm7l8p+mm7l+mm1l8 =1485.2 us; new sim base mm7l8p 70.77 us vs S4 54.35 us = **-23.2%** (old version 64.50 vs54.42=-15.6%); applying and fusing reductions (no 35 extra launches): **-370 us** ESTIMATE (products chain ~1115; floor weights622.7MB/862=722 + reduction).
- B. Decode-tail norm/lc restructure: precompute 3 lc hidden norms in one norm launch, fuse post_norm+mlp_norm sequential pairs, batch lc gate/up hidden half (one M3 read12.6MB; embed half per slot) split-input lc kernel: norm chain267.2 + lc part of mm1l8: **-130 us** ESTIMATE (bytes save ~90MB floor104; launches/barriers rest).
- C. Exchange cell packing: 4 float values per 16B cell with one tag per 64B line (4 cells), fixed card-order sum; cuts PCIe cell payload 20%: **-70 us** ESTIMATE (ar path; pick stays spin wait).
- D. Attention project/head small kernels: vector/coalesced q+value project kernels (currently q69.6+value81.3 for 25.2MB floor29.2) and head/q? redundant remove; head123.7 floor37.6: **-150 us** ESTIMATE (q+value ~100, score/sum/head ~50).
- Chain forecast: 3117.0 -370 -130 -70 -150 = **2397 us** ESTIMATE (<=2400). Refuted if next measured short chain/step not <=~2450 or checks fail. (Independent work overlap not counted in chain; see 3.)

(3) Steps that can run beside each other in ONE launch (groups behind each other; independent, from waits-for DAG):
- initial: norm(embeddings) 1 and norm(anchor_head) 2 (roots; fuse norm2 launch groups).
- each layer: norm(q_a) b+2 and append b+4 are independent after launch1 mm b+1 (both wait b+1); fuse normqa+append groups side by side. (q_b waits normqa; score waits both qproj+append.)
- each layer value b+9 waits sum4 b+8 and gate from b+1; no second independent branch.
- tail: final norm95 -> shlds2 96 (on chain, 418us) and lc hidden norms for slots0..2 (98,108,118) are independent; precompute hidden norms and run beside shlds2 in one launch groups; lc hidden norm + lc embed norm per slot are independent (108 vs109) and can be one launch.
- each slot: conf t+8 waits ar t+6 and hidden95; head t+7 waits ar+shlds2; head & conf independent -> fuse conf block into head launch (one launch; conf not on critical chain).
- off-chain slack total max167.0 us short (append5x, initial anchor norm, conf3x, slot0 lc-low, hidden norms etc); dependent launches remain serialized (rule: dependent fusion loses).
No card job this round: waiting for this forecast/plan; next card job only for this bundle.

## READY-CARDS (whole12 startup fault 05:57, not a kernel of this lane)
- whole12 (S4 fused products) failed before loading weights or launching any model kernel: journal reports a
  CPF (UTCL2 client 0x4) no-retry page fault at page 0x1157200000, process probe, VMID8. The card0 kernarg ring
  was logged at 0x1157400000, so the fault page is exactly 2 MiB below the kernarg ring; wait snapshot rank0
  rptr=0 wptr=2 sig=1 completion failed, rank1/2 rptr=0 wptr=0. This is the known start-up fault (COMMON point 9,
  same as attn/ordered1, q8/fuse_probe and core's 04:xx logs), at the first upload after activate. No model
  kernel ran (fatals at `status zero` upload before weights).
- Program order still prepare_compute -> all load_hsaco -> allocations -> host address check (7614 launches/
  31362 addresses PASS incl S4 partial/counter pointers) -> activate -> uploads; CPU address proof newer than
  fault: work/fault/whole12_startup_proof.txt (card0 ring 0x1157400000 - fault 0x1157200000 = 0x200000;
  fault address is not inside any listed allocation; addrcheck12 PASS 9 arms 25002/101718). S4 CPU proof
  test_l14 PASS (relL2<=3.82e-7, counters reset), program9 PASS (scratch3.55MB), simulator new version
  mm7l8p70.77 -> mm7lS4 fused55.77 us (-21.2%).
- Fault guard blocked lane draft; NO-CARDS present (coordinator/FG clears). No change of limits; no card retry
  before reopen.
## B PART: normS PRECOMPUTED LC HIDDEN NORMS (06:28, CPU proof only; HOLD blocks cards)
- Program allocates lc_pair[M][2D] (172KB scratch, total3.66MB); normS kernel grid7 writes all 7 hidden norm rows at stride2D in one launch; tail loop removes per-slot norm(hd) (3 launches tail3) and lc embed norm writes pair[m][D:2D]; lc mm reads pair[m] contiguous as before.
- CPU: normS relL2 5.82e-8, holes untouched; program11 PASS; addrcheck14 9 arms 24246/100554 PASS (tail3 plan now 125 real launches, 377 address count); emustep10 PASS two steps 125 launches each equal across best6+tail3 and +s4 no differing launch.
- Card blocked: gpuq closed HOLD safety latch (06:09:56), unchanged at06:28; no cards touched. Whole14 never ran; explained.

## EMUSTEP WHOLE-STEP CPU PROOF (06:22, work/emustep.log, 2m07 heavy)
- tests/test_hy41_draft_emustep.cpp runs arm best6+tail3 and best6+tail3+s4 through the real CPU emulator launch lists: all 5 layers, 3 cards, tail3, two consecutive steps, 127 launches per card; scratch starts NAN (unwritten products caught), counters area zeroed.
- Compares all scratch (excluding partial+counter area), embeddings and 5 caches after EVERY launch for both arms: PASS step1 all127 equal, PASS step2 all127 equal, no differing launch (`PASS emustep two consecutive whole draft steps, 127 launches each, all 3 cards, no differing launch`).
- Bug that whole13 exposed and fix: first version stored counters at s.d+partial_bytes inside reused partial area; following product's counter overlapped previous product's partial floats, so counters were nonzero and last-WG never ran (whole13 tokens0/3 hidden1.32). Fixed: unique counter per (op,segment) in dedicated 32KiB counter area after max partial span (DenseSeg.rows_per_group/act 64-bit address); trace 2 steps checks reset between products/steps/layers and tail slots. CPU tests: test_l15 relL2<=3.82e-7 counters reset; program10 scratch3.49MB; addrcheck13 PASS.
- Card job whole14 did NOT run: gpuq closed: HOLD: safety latch (06:09:56). gpuq recover --dry-run: refused-unknown (systemctl is-active mi50-guard/mi50-vram1-watch/vifted timed out 3 s); hold_diagnose.py --release verdict failed reason same + "[quote removed]". Per owner rule STOP and ask the user; cards not touched.

## ROUND 16: NORMF FUSED POST+MLP NORM (CPU PROOF) + HOLD ROOT CAUSE
- New kernel `vj_hy41_draft_normF` (NormFKA 56 B) in ops/kernels/vj_hy41_draft_ops.hip: one 256-thread workgroup per row, grid M; computes post_norm (x=x*rsqrt(mean(x^2)+eps)*w_post) then mlp_norm (residual=x+residual; out=residual*rsqrt(mean(residual^2)+eps)*w_mlp) in one launch; explicit __syncthreads after each sum result is read fixes the earlier shared-lds race. Strict gate VGPR 19, SGPR 42, LDS 1024, 0 scratch, TEXT 1612 B PASS. DraftProgram emits it only when DraftBinding.normf (arm sw.normf); 5 launches removed per step (post+mlp -> 1 per layer).
- CPU proofs: tests/test_hy41_draft_emu.cpp normF **bit-identical** to norm(post)+norm(mlp) at M=7/1, n=3072/1024 and relL2 4.0e-8..8.7e-8 vs double (work/emu_normf.log); hy41_fp_check normF vs norm PASS same rounding instructions/mode (work/fpcheck_normf.log); tests/test_hy41_draft_emustep.cpp two consecutive whole 3-card steps baseline best6+tail3 vs +s4 vs +s4+normf (125 launches B/S, 120 launches N) compares scratch(excl partials)/embeddings/caches after every launch: **PASS** (work/emustep11.log); program12 PASS scratch 3.76 MB; addrcheck15 PASS 11 arms x 2 cases x 3 cards stamped/plain = 28,590 launches / 119,778 addresses (negatives rejected) (work/addrcheck15.log); gpu-cpu.log refreshed; proof `proofs/hy41-draft-normf` (baseline 3255 forecast 3215, 40 us, 5 layers x 8) + `proofs/hy41-draft-s4` updated, card_gate after commit.
- HOLD root cause (read-only evidence, do not edit /var/lib/gpuq): /var/lib/gpuq/HOLD content is exactly `Command '['/usr/bin/systemctl', 'is-active', 'mi50-guard', 'mi50-vrmem1-watch', 'vifted']' timed out after 3 seconds`, mtime 06:09:56.917, i.e. written by gpuq-safety (broker.py safety() catches TimeoutExpired and writes HOLD), not a person. journalctl -u gpuq-safety shows the python traceback at 06:10:01 and systemd unit lines at 06:09:58/59 (source timestamps), but journald ingested those unit lines at realtime 06:10:38.55 (> hold_time+15 s). hold_diagnose.py history(at) queries --until ts(at+15)=06:10:11 and therefore sees only the traceback, not 'Main process exited'/'Failed with result', concluding 'a person may have set it' (rc2). GPUQ `recover --dry-run` refuses-unknown because the latch reason is the timeout text, not a known reason. Trigger: system load average 61 at 06:09 (attn lane `emu_scan` using ~16 cores since 06:05, visible in ps), so the broker's 3 s systemctl call timed out. gpuq-safety.service is failed (Restart=no) and gpuq-recover.timer skips while HOLD exists. Hardware checks in hold_diagnose passed (no problems listed except the monitor-authorship line); no stop flags/TRIPPED/NO-GPU-STOP/PAUSED. Cards untouched. Needs owner/coordinator: fix hold_diagnose journal window or wait for owner approval to run `hold_diagnose.py --owner-approved '...'`; do NOT edit hold by hand.
- Card job whole15 (arms cur / best6+tail3 / +normf / +s4 / +s4+normf, short+long, --dump, -p hy41-draft-s4,hy41-draft-normf) ready; attempted after commit (result below).
- whole15 attempt 06:59:39 (commit 8f26c52d, gate PASS 340 us claimed): `gpuq: closed: HOLD: safety latch`, rc=1, sec=0, no kernels ran, log work/cards/whole15.log; explained (EXPLAINED.tsv 06:59:53). No card measurement possible until HOLD cleared.

## ROUND 17: NORMV/NORMFV VECTORISED NORMS (CPU PROOF); HOLD STILL CLOSED
- New kernels `vj_hy41_draft_normv` and `vj_hy41_draft_normFv` in ops/kernels/vj_hy41_draft_ops.hip: float4 (16 B) loads/stores per thread (3 chunks at n=3072, 1 at n=1024), 64-lane wave shuffle reduction + 4 wave sums in fixed order 0..3, one barrier per sum instead of 8-barrier shared tree; normFv uses two separate 4-float shared buffers. Same per-element arithmetic/FMA order; only reduction order changes (deterministic, relL2 <=8.6e-8 vs double). Strict gate PASS: normv VGPR20 SGPR26 LDS16 SCR0 TEXT1112; normFv VGPR27 SGPR29 LDS32 SCR0 TEXT1372.
- Arm `sw.normv` maps norm ops to normv and NormF ops to normFv (21 launches per step; NormS unchanged); baseline kernels untouched. Program layout unchanged. check_launch_plan validates n%4==0 and 16B alignment of all normv/normFv pointers plus extents.
- CPU proofs: tests/test_hy41_draft_emu.cpp normv add+sum relL2 2.68e-8..6.46e-8 vs double (M=7/1, n=3072/1024), normFv **bit-identical** to normv+normv and relL2 <=8.64e-8 (work/emu_normv.log); hy41_fp_check normFv vs normv and normv vs norm PASS same rounding kinds/mode (work/fpcheck_normfv.log); tests/test_hy41_draft_emustep.cpp 4 arms (B=best6+tail3 125 launches, S=+s4 125, N=+s4+normf 120, V=+s4+normf+normv 120) two consecutive whole 3-card steps, all scratch(excl partials)/embeddings/caches equal after every aligned launch PASS (work/emustep12.log); program13 PASS; addrcheck16 PASS 13 arms x 2 cases x 3 cards stamped/plain = 33,024 launches / 139,212 addresses (negatives rejected).
- Proof `proofs/hy41-draft-normv` (baseline 3255 forecast 3150, 21 layers x 5 us = 105 us ESTIMATE; refuted if <60 us at pos1/pos2048 or verify fails; cpu log draft/work/gpu-cpu.log refreshed with emustep12/emu_normv/program13/addrcheck16/fpcheck_normfv). Card job whole16 (7 arms: cur, best6+tail3, +normf, +normv, +s4, +s4+normf, +s4+normf+normv, short+long --dump, -p hy41-draft-s4,hy41-draft-normf,hy41-draft-normv) ready; attempted after commit.
- HOLD unchanged at 07:0x: gpuq status closed: HOLD safety latch since 06:09:56; load average ~61 (attn emu_scan still running). No card measurement; cards untouched.
- whole16 attempt 07:12:13 (commit d714d634, gate PASS 445 us claimed): `gpuq: closed: HOLD: safety latch`, rc=1, sec=0, no kernels ran, log work/cards/whole16.log; explained 07:12. Still blocked on owner/coordinator clearing HOLD.

## ROUND 18: 64-BYTE LINE EXCHANGE (CPU PROOF); HOLD STILL CLOSED
- New 64-byte line exchange (matching split core/hy41_line.hpp arithmetic, copied as draft_line_mix/part/tag/check in core/hy41_draft_gpu.hpp): DraftLine = 15 words + check over all 60 bytes + tag. 21504 floats = 1434 lines vs 7168 16-byte cells (-20% payload/stores): sender 4 lanes/line write 16B quarters + check (quad XOR via two __shfl_xor); receiver validates via quad XOR over all 4 quarters, whole 64-lane wave spins with wave_and (shuffle lockstep) and 0.2 s timeout; sum order unchanged card order (0+1)+2. New kernels `vj_hy41_draft_ar` (23 groups, block256) and `pick` (line0, block64); old cell kernels kept as `_cell` names (arm sw.lines=false = baseline; true = line layout); one inbox BO of max size holds either layout; check_launch_plan validates both grids/alignments/extents.
- Strict gate PASS: ar VGPR31 SGPR44 SCR0 TEXT3504; pick VGPR32 SGPR32 SCR0 TEXT2068; ar_cell 20/36/1840; pick_cell 8/27/992.
- CPU proofs: test_ex_emu line sum n=128/21504 3 cards scaled/plain bit-exact card order + relL2<=1e-6, sender packs valid lines, wrong-tag and one-word torn line rejected with status=1 and zeroed lines, pick tie/pack/failure token0, cell baseline still exact (work/test_ex_line.log); emustep13 two consecutive whole 3-card steps 4 arms PASS (work/emustep13.log); program14 PASS; addrcheck17 PASS 15 arms both cell/line x 2 cases x 3 cards stamped/plain = 37,458 launches / 158,646 addresses (work/addrcheck17.log); gpu-cpu.log refreshed; proof `proofs/hy41-draft-lines` (baseline 3255 forecast 3190, 13x5=65 us ESTIMATE; refuted if <35 us).
- HOLD unchanged (gpuq closed safety latch since 06:09:56; load ~61 from attn emu_scan). Card job whole17 (9 arms incl +lines isolated and +s4+normf+normv+lines final, short+long --dump, -p hy41-draft-s4,hy41-draft-normf,hy41-draft-normv,hy41-draft-lines) prepared; attempted after commit (result below).
- whole17 attempt 07:28:45 (commit 9eb29ca9, gate PASS 510 us claimed): `gpuq: closed: HOLD: safety latch`, rc=1, sec=0, no kernels ran, log work/cards/whole17.log; explained 07:28. HOLD still needs owner/coordinator clear.

## ROUND 19 (prompt round 26, 08:5x): HEAD SHARING IN DRAFT ATTENTION (CPU PROOF); HOLD STILL CLOSED
- New `vj_hy41_draft_scoreH` (one group loads 4 pools' cache keys once, evaluates kDraftAttnHScore=4 heads; grid ceil(nh/4)*ceil(np/4)) and `vj_hy41_draft_sum4H` (one group reads each cache value once, accumulates kDraftAttnHSum=3 heads with the same sum_multi<16> order and reused 7KB LDS; grid ceil(nh/3)*32) in ops/kernels/vj_hy41_draft_split.hip. Selected only when sw.hshare and n_pools>=kDraftAttnHPools=128 (long context; short keeps old kernels). Long duplicate reads DERIVED: score keys 131->36 MB, sum values 116->42 MB at pos2048.
- Strict gate PASS: scoreH VGPR61 SGPR21 LDS0 SCR0 TEXT1852 (5-wave>40); sum4H VGPR64 SGPR40 LDS7168 SCR0 TEXT2488 (5-wave>40; H=4 failed 71>64 so HSum=3). hy41_fp_check scoreH vs score and sum4H vs sum4 PASS same rounding kinds/mode (work/fpcheck_hshare.log).
- CPU proofs: test_emu attention scoreH **bit-identical** to score and sum4H **bit-identical** to sum4 for nh=1,2,9,10 and np=3,6,40,64,515 (all full/partial head batches); outputs still relL2<=1e-6 vs double (work/emu_hshare.log); emustep14 two consecutive whole 3-card steps 4 arms PASS (work/emustep14.log); program15 PASS; addrcheck18 PASS 17 arms incl hshare x 2 cases x 3 cards stamped/plain = 41,892 launches / 178,080 addresses (work/addrcheck18.log); gpu-cpu.log refreshed.
- Proof `proofs/hy41-draft-hshare` (long baseline 3975 forecast 3825, layers5 x 30us = 150 us ESTIMATE; short unchanged; refuted if <80 us faster at pos2048 or verify fails). Card job whole18 (11 arms incl +hshare isolated and +s4+normf+normv+lines+hshare final, short+long --dump, -p hy41-draft-s4,hy41-draft-normf,hy41-draft-normv,hy41-draft-lines,hy41-draft-hshare) ready; attempted after commit.
- HOLD unchanged 08:5x (gpuq closed safety latch since 06:09:56; load ~61 attn emu_scan still running). No card measurement; cards untouched.
- whole18 attempt 08:52:52 (commit f9d69677, gate PASS 660 us claimed): `gpuq: closed: HOLD: safety latch`, rc=1, sec=0, no kernels ran, log work/cards/whole18.log; explained 08:53.

## ROUND 27: PRODUCT VARIANTS REFUTED IN SIMULATOR; NORMSV STRIDED NORM (CPU PROOF)
- S4 simulator variants (same new simulator version, harness shape rows=6144 cols=3072 37.75MB, base mm7lS4 mult4 55.33-55.55 us):
  * mm7lS4g (x read directly from global per k, no LDS staging/barriers): 139.19 us - REFUTED (loads62%, memory29%, arithmetic21%; broadcast global x loads far slower than LDS).
  * mm7lS4p (row-pair 2x64-row blocks per WG, half grid mult2; local 36% vs 75%, but groups192 vs384 and block strides multiple 4KB): 58.29 us vs 55.33 +5.3% - REFUTED (memory69 vs73, arithmetic48; fewer WGs/occupancy outweigh local saving).
  * mm7lS4r (k order rotated by phase to spread 4KB channels, unroll4: 62.33 us; full unroll: 77.38 us) - REFUTED (dynamic k address/extra instructions, memory busy52-64); phase rotation loses.
  All three kernels reverted; vj_hy41_draft_l.hip back to HEAD SHA 32c59661.
- New `vj_hy41_draft_normSv` (ops/kernels/vj_hy41_draft_ops.hip): strided twin of normv for NormS (out[m*out_stride+i], float4 loads/stores, 64-lane wave shuffle + 4-wave barrier, same arithmetic); strict gate PASS VGPR16 SGPR24 LDS16 SCR0 TEXT840. Under sw.normv NormS maps to normSv (22nd normv launch). Check enforces n%4, out_stride%4 and 16B alignment of x/w/out.
- CPU proofs: emu normSv strided relL2 5.94e-8 vs double, **bit-identical to normv rows**, stride holes untouched (work/emu_normsv.log); hy41_fp_check normSv vs normv PASS same rounding kinds/mode (work/fpcheck_normsv.log); emustep15 two consecutive whole 3-card steps 4 arms PASS incl V arm normSv (work/emustep15.log); program16 PASS; addrcheck19 PASS 17 arms x 2 cases x 3 cards stamped/plain = 41,892 launches / 178,080 addresses (work/addrcheck19.log); gpu-cpu.log refreshed.
- Proof hy41-draft-normv updated: baseline 3255 forecast 3145, 22 layers x 5 us = 110 us ESTIMATE; whole19 job (same 11 arms as whole18, short+long --dump, -p s4,normf,normv,lines,hshare) attempted after commit.
- whole19 attempt 09:27:16 (commit 6c4946e4, gate PASS 665 us claimed): `gpuq: closed: HOLD: safety latch`, rc=1, sec=0, no kernels ran, log work/cards/whole19.log; explained 09:27.
- HOLD unchanged 09:27 (gpuq closed safety latch since 06:09:56; load ~61 attn emu_scan still running). No card measurement; cards untouched.

## ROUND 28: PARALLEL LOCAL PICK (PICKP, LINE ARM); CPU PROOF
- MEASURED whole10 COST: pick 75.4 us for 3 tail slots (25.1 us each); old line pick thread0 scans parts[count] (158 Best per card) sequentially. New `vj_hy41_draft_pickp` (ops/kernels/vj_hy41_draft_ex.hip, block256, grid1): 256 threads scan parts with coalesced stride loads, fixed pairwise tree over shared Best[256] (max value/tie lower id, total order), then wave0 runs the same 64-byte line exchange as pick (quad XOR check over 60 B + tag, wave_and spin/0.2 s, failure status1/token0). Strict gate PASS pickp VGPR32 SGPR32 LDS2048 SCR0 TEXT3204 (6-wave).
- Arm sw.pickpar (used when lines also on; pickp block256); old pick block64 and pick_cell retained. Program/check updated: pickp grid1/block256 and line alignment/extents checked.
- CPU proofs: test_ex_emu pick and pickp both pass count=1/158 ties, peer line pack, untouched slots, failure exit token0, torn-line status1 (work/test_ex_pickp.log); emustep16 two consecutive whole 3-card steps 4 arms PASS (work/emustep16.log); program17 PASS; addrcheck20 PASS 19 arms x 2 cases x 3 cards stamped/plain = 46,326 launches / 197,514 addresses (work/addrcheck20.log); gpu-cpu.log refreshed.
- Proof `proofs/hy41-draft-pickpar` (baseline 3255 forecast 3210, 3 pick launches x 15 us = 45 us ESTIMATE; refuted if <25 us faster than best6+tail3+lines at pos1/pos2048 or verify fails). whole20 (13 arms incl +lines+pickpar isolated and final +pickpar, short+long --dump, -p s4,normf,normv,lines,hshare,pickpar) attempted after commit. HOLD unchanged 09:3x; cards untouched.
- whole20 attempt 09:47:07 (commit 01197295, gate PASS 710 us claimed): `gpuq: closed: HOLD: safety latch`, rc=1, sec=0, no kernels ran, log work/cards/whole20.log; explained 09:47.

## 2026-12-25 19:10: second candidates, 4 to 6 slots, own history (CPU, DERIVED)
None pays: tree +0.4 % en, -4.2 % code; 5 slots at best +0.8 % mean; own history at best +0.2 % mean. Keep fixed 0.80. Scripts and logs in work/tree, tables in draft2/work/INBOX.md. No tree design (limit was 8 %).
