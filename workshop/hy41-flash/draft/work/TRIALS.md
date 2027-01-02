## T1 (12-24 22:2x) vj_hy41_draft_mm, row groups of 8, M=7, card mm1.log (one card)
MEASURED: correct (relL2 1.6e-7..2.3e-7), 307 GB/s of weights over a layer + tail (878 MiB in 3.00 ms; 215-451 GB/s by matrix).
Forecast was 840 GB/s: REFUTED. Cause (DERIVED from the loads): every lane re-loads its 7x8 inputs (224 B) per 8 rows x 16 B of
weights, 1.75 input bytes per weight byte through the vector path. Next: 64 rows per wave from 64x8 tiles, inputs by scalar loads.
## T2 (22:42) card mm2-ops1: 64-row tiles, one wave per group, scalar inputs
MEASURED: ops kernels correct (norm 20 us, silu 7.7, fuse 7.2, head 46.7 per 40320 words, conf 13.4). Products 65 GB/s (14.19 ms
for 878 MiB), eh relL2 1.39e-6 above the 1e-6 limit. Forecast (faster than 307 GB/s) REFUTED: 25..630 workgroups with one
16-byte load in flight each are bound by memory latency.
## T3 (23:1x) card mm3-attn1: 4 waves per 64-row block, 4 loads in flight, pairwise sum
MEASURED: products correct (relL2 <= 7.0e-7), 152 GB/s, 6.08 ms for 878 MiB; better than T2, still half of T1 (307).
Attention (append + one kernel, 11 heads, M=7): 337 us at 263 positions, 951 us at 2048 positions; M=1 450 us at 2048;
append 9.3 us; relL2 <= 9.6e-7. Five layers at full selection: about 4.8 ms per draft step (DERIVED).
Consequence (DERIVED): a draft step now costs about 11 ms of kernels per card (products 6.1 + attention 4.8 + small), against
the 1.55 ms priced. With the plain target step at 30.3 ms drafting could already gain; near the goal of 4 ms per token it loses.
Next: (a) products: split every block's columns over several workgroups (partials + one reduce launch) or interleave 2 blocks
per group, so that thousands of waves are in flight; (b) attention: one workgroup per head is bound by 11 groups; split the
positions over groups (as vj_hy41_sparse does: 48 groups) and keep the scores out of global memory.

## T4 plan (23:40)
ESTIMATE 350 GB/s via whole 128-byte lines, 8/16 rows per group, refute over 2631 us products. No target-step credit.

T4 offline (23:49) MEASURED split.elf: q 39, value 40, score 62, softmax 12, sum 15 VGPR, zero scratch, 12356 B total incl append. Strict gate PASS on extracted ELF. No card timing yet. DERIVED grouped expert bytes for M=8: 8.124 GB per block, unique fraction 0.506 vs old 0.75 estimate, English 42 rows only. ESTIMATE grouped verify 7.53 ms M=8 under 24 TFLOP/s ceiling, not a timing.

T4 (23:56): MEASURED CPU emu relL2 <=3.59e-7 R8/R16 across 192..6144 columns, <=3.02e-7 split attention incl NaN tail and 515 pools. FP16 envelopes and guard/address tests PASS. MEASURED wide ELF 46 VGPR, 7168 B LDS each, 0 scratch. Guarded card job mm4-attn2 waiting. No speed claim.
T5 correctness (23:56) MEASURED replay HC head CPU with real weights and layer-41 l_out vs result_norm: relL2 7.78e-8..1.59e-7 (en,de,code at 0,1,16). Rollback across position 2048 PASS all 8 stop positions with emulated index pick and synthetic ids. Not a real draft acceptance result.

T6 plan: ESTIMATE row-major head M7 at 500 GB/s, refute over 496 us, no extra weights.

T6 MEASURED CPU GGUF BF16 R2 and R4, three card ranges, first/middle/last groups: relL2 2.33e-7..2.59e-7, DPP bitwise equal to shuffle, 45/55 VGPR, no LDS or scratch. DPP replaces 56/112 ds_bpermutes with 42/84 fused adds and 14/28 moves. Not run on GPU.
T7 MEASURED reference --full first failed on padded output dims [3072,120832,1,1], fixed and PASS all 91 tensors, textbook attention relL2 7.38e-7. History permutation sensitivity 4.51e-6 (not a kernel pass). Tied ids 1 and 128 now select 1 in CPU emu. MEASURED teacher forced pre-cache F32 reference English anchors 31..38, 7.75 emitted/step, 54/56 matches; first six slots 8/8, last 6/8. Too short and overlapping for generalization.
T8 DERIVED DraftProgram 115 launches per card, 17 sums, 7 picks, 7 embed requests; scratch <=2863360 B. Updated pricing: local q_b/k_b gives 1056 MiB/card, 1.318 ms at 840 GB/s; unoverlapped all-peer sums >=251 us x8. ESTIMATE 1.65 ms incl small exchanges before launches. The old 1.55 ms requires overlap or reduced reads. No claim from target step3 (16.6 ms, no draft).

T8 CPU full DFly synthetic wiring PASS e93e1763 (exec.log, 11.39 s CPU wall, maxrss 45904 KiB); 3 ranks, 5 layers, 7 predictions, full TP sums and token-dependent embedding sequence. Zero branches isolate residuals and tied logits, not a random-weight or engine timing test.

## T4 card returned 00:17:50 (cards/mm4-attn2.log, rc=0)
MEASURED M=7 one card: R8 4404.5 us/878 MiB (209 GB/s, 24.9% of 840); R16 4919.2 us (187 GB/s, 22.3%); T3 6075.5 us, T1 3000 us. Both refute 2631 us forecast. Worst relL2 3.53e-7. Tiled logits regressed 788.7 -> 1018.9/1104 us. Whole lines alone do not rescue vector-path activation reloads; no more slice-width tuning.
MEASURED split attention M=7: append 9.1 us, 105.1 us at 263 positions vs T3 337.4, 357.4 us at 2048 vs 951.4; relL2 <=3.08e-7. Refutes 300 us forecast. Sum still rereads every pool separately per query, DERIVED 161.5 MB for 7*11*512*4096 bytes plus 26 MB for score. Next structure must share values across all 7 queries. DERIVED price4.py five layers without duplicated k_b/v_b or tail, 9.451 -> 4.769 ms at 2048 (T3 -> R8 + split), 6.381 -> 3.508 ms at 263. q_b timed for 32, not local 11, and no norms/activations/collectives; not an actual draft step.

T9 MEASURED CPU block-real.log, all five real DFly layers, 192 gate rows + 1 kv_b head per layer, synthetic activations/history, guard pages. Max relL2 vs double MM7 5.31e-7, R8 1.95e-7, R16 2.68e-7; 16 and 1200 positions plain attention 7.98e-7, split 2.73e-7. FP16 envelopes PASS. IronGate card_gate.py draft hy41-draft-block PASS (1000 us hypothesis only).
T10 incomplete: first joined compile name collision on silu (fixed in test). join2.log target row 0 id 17 -> 80577 correct. MEASURED 237.03s elapsed at manual stop, 145640 KiB maxrss, released one of two light slots rather than holding ~15 minutes. Full 42-layer join NOT PASSED yet.

T11 (00:28) checkblock.log PASS full-shape TP3 CPU emulator at positions 1/16/1200 baseline vs R8 + split, all seven predictions and confidence values equal; normalized residual vs double. MEASURED CPU test wall 31.99/31.74/62.95 s, not GPU speed. Synthetic zero branch weights; separate real-block tests T9.

## T12 (01:10) whole draft step program + crash of whole1 + address proof (CPU only, no card timing)
- Created tools/hy41_draft_block.cpp (3 cards, real draft weights streamed in pieces, target output BF16 + token_embd Q8_0, tiled FP16 sparse cache, 7 rows, 3 arms: plain / split attention / split+mm8), ops/kernels/vj_hy41_draft_ex.hip (ar/pick/embed/copy), core/hy41_draft_check.hpp (per-card launch list + address check), tools/hy41_draft_inputs.py + cases short (pos 1, real anchor/bonus/cache from en.hyg) and long (pos 2048, synthetic 2048-row cache, 514 pools).
- CPU: test_ex PASS (sum order/pack/timeout, pick ties, Q8_0 embed bit exact incl subnormal scales, copy; guard pages); draft_emu PASS; block-real PASS (prior). mm7w strict gate 64 VGPR / 14336 B LDS / 0 scratch; attn7 baseline 75 VGPR 0 scratch 64848 B LDS (waiver tiled 80; occupancy already 1 WG/CU from LDS).
- whole1 card run (01:02) FAILED before timing and crashed the PC: card 0 finished, cards 1/2 faulted at 0x0 and 0x10517cd000. Cause: enqueue_step sent card 0's op list to all three cards; 0x10517cd000 lies in card 0 arena/scratch. Fixed in core/hy41_draft_check.hpp (per-card op list, host check of every argument address against that card's allocations/peer inboxes before enqueue; rerun on every step). CPU address log work/addrcheck.log: 8436 launches / 31440 addresses across 2 cases x 3 arms x 3 cards x stamped/plain PASS; negative controls reject cross-card list, null pointer, foreign-card pointer. Card job not retried: cards closed (NO-CARDS, coordinator only). Next: whole2 after reopen; timing forecast still unmeasured.

## T13 (01:36) coordinator review fixes (CPU only, no card timing)
- core/hy41_draft_check.hpp: pool indices are addresses too: each uploaded pool value checked on host against that card's cache capacity (pool < capacity/kPool, ascending, implied tile bytes inside cache allocation; cache allocation covers capacity*KvRow*2; AttnDKA n_pools == uploaded count; append anchor+M <= capacity); upload_case rechecks pool values against each card's cache allocation. Fixed `s.rows % 64u` precedence bug.
- tools/hy41_draft_block.cpp: --once mode (one case, plain arm only, one step on three cards, read status words card0/1/2, exit).
- CPU log work/addrcheck.log (28 lines): 8436 launches / 31440 addresses PASS both cases x 3 arms x 3 cards x stamped/plain; negative controls reject cross-card list, null, foreign-card pointer, pool-index 514/514, null pool list. Probe rebuilt. NO-CARDS untouched; waiting coordinator reopen.

## T14 (01:50) attention sum2/score2 on the CPU (no card timing yet)
- Analysis of existing split kernels: score's disassembly (62 VGPR) reloads q (9 dwords x 7 queries) from global per pool per lane (90 MB L2 traffic at 2048) with 27 s_waitcnt per query, though key conversion is hoisted outside the m loop; sum kernel is per-query and rereads the 512-dim latent 7x per head (161.5 MB logical L2 traffic) with per-position branches/waits.
- New kernels in ops/kernels/vj_hy41_draft_split.hip: score2 (head q staged in LDS 16128 B per group of 32 pools; same dot/shuffle order) and sum2 (all 7 queries share each latent half4; 8 pool stripes in LDS, 32 dims per group). Strict gate: score2 62 VGPR/0 scratch/16128 LDS, sum2 27 VGPR/0 scratch/7168 LDS.
- CPU proof: tests/test_hy41_draft_emu.cpp split2 attention relL2 1.55e-7..3.01e-7 vs double at positions ~263 and ~2041, all heads; no mismatch. Address check extended to 4 arms: 11328 launches / 42720 addresses PASS, negatives rejected (work/addrcheck.log). No GPU claim until whole2 then whole3 run.

## T15 (01:57) joined loop PASS on CPU
- tests/test_hy41_draft_join.cpp full run completed: PASS full CPU TP3 draft + 42-layer target, forced rejection and overwrite (synthetic), elapsed 918.88 s (15.3 min), maxrss 145,492 KiB, work/join_full.log. Target rows pos0 id17->80577, pos1 id80577->0, pos2 id80577->0, pos2 id0->80577; emitted 0 then high after overwrite. Synthetic zero-branch weights as before (wiring/dependency proof, not real-weight accuracy); real-weight block and golden checks are separate.

## T16 (01:59) whole2 on the cards PASS (one plain step, short case)
- Coordinator-authorized single job `whole2` (card.sh -m "fix: ..." --once, short.dfin pos=1). MEASURED rc=0: address check before launch 443 launches / 1481 addresses per card, 1329/4443 total PASS; loaded 0.66 GiB draft weights + 0.60 GiB output/token_embd per card in 6.09 s; ONCE case=0 pos=1 status card0=0 card1=0 card2=0 PASS; peak memory C [49,46,51], junction [50,50,54] C. No fault/hang. NO-CARDS recreated after exit; whole3 (4 arms timing + reference check) awaits coordinator review/open.

## T17 (02:07) WHOLE3 MEASURED on three cards (4 arms, real weights, short pos1 & long pos2048)
- MEASURED median step us, cards time: case0 pos1: plain 7967, split 7323, split+mm8 6374, split+mm8+attn2 6401. case1 pos2048: plain 11271, split 8849, split+mm8 7912, split+mm8+attn2 7435. Forecast hy41-draft-arms 9839: held at pos2048, best 7435 (2404 below). Full-step split saving 2421 us vs probe-derived 2970 (81.5%), short pos1 split saving 644 vs 1161 at 263-pos probe.
- Long card0 COST (stamped, attn2): mm7w 2545 (534 MB, 210 GB/s), mm1 1341 (216 MB, 161), shared2 768 (248 MB, 322), head 288 (72 MB, 251), score2 521, sum2 553, softmax 56, q 69 + value 84, ar 542, pick 176, embed 16, norm 413, silu 23, conf 55, append 20, fuse 2; sum 7475, timed 7435.
- REFUTED score2: 521 us vs old score 355 us (+166) despite cutting 90 MB q global traffic; only 187 groups/748 waves vs 1419/5676 waves, occupancy loss beat LDS staging. sum2 saves 636 us (553 vs 1189). Next arm keeps old score with sum2.
- Correctness: tokens 7/7 all arms both contexts; cards bitwise equal (hidden/conf/picked); hidden relL2 vs order-different FP32 ref 2.397e-4..2.496e-4 short, 3.81e-5..4.32e-5 long; conf max 9.22e-5 short, 2.09e-5 long. rc=1 only because hidden check threshold 2e-5 < allowed FP16 storage ULP effect (single real-layer cache rows 2.66e-5 vs ideal half, block-real.log). Test corrected to tokens exact + hidden<=5e-4 + conf<=2e-4 + cards bit-equal + cross-arm token check; no kernel change.

## T18 (02:16) LDS-x BF16 products mm7l/mm1l CPU proof
- New module ops/kernels/vj_hy41_draft_l.hip: mm7l (63 VGPR, 7168 B LDS, 0 scratch) and mm1l (32 VGPR, 1024 B LDS, 0 scratch). Each of 4 waves splits columns into quarters; per 64-column chunk x is staged in the wave's own LDS slice (float4 broadcast reads), weight tiles still 16B vector loads. Same FMA order as mm7/mm1: bit-identical (bitdiff=0) on real shapes incl cols 3072,1024,6144,2816,2560 multi-seg and M=1 6144/1024; relL2 vs double <=1.11e-6 (mm1 identical on 6144-term random dot).
- Address proof updated for 4 next arms: 12072 launches / 45624 addresses PASS. Forecast for whole4: 7435 -> 5491 us (ESTIMATE 2x product bandwidth), refuted if new best not >=800 us faster at pos2048 or any check fails.

## T19 (03:43) whole5 pre-launch FAIL: stale embedded gate table
- whole5 (sum3/shlds/l8 first attempt) failed at load: `vj_hy41_draft_split: kernel 'vj_hy41_draft_sum4' not listed in ops/kernels/hsaco_gates.txt` before any launch. Cause: probe binary linked `tp/obj/hsaco_gate.o` built before the new gate entries were added to the generated `hsaco_gates.inc`; module files had the entries. Fix: rerun `buildblock.sh gates` then rebuild `objects hsaco_gate` and `probe`; `card.sh explain whole5` recorded. Preflight confirmed linked after last list change. No kernel fault.

## T20 (04:00) WHOLE6 MEASURED (5 arms, short pos1 & long pos2048, tokens 7/7, cards bit-equal)
- MEASURED step_us median: (short/long) cur 4569.3/5475.0; cur+sum3 4573.8/5447.5; cur+sum4 4564.0/5274.0; cur+sum3+shlds 4243.1/5105.2; cur+sum3+shlds+l8 3982.4/4843.5.
- Card0 long COST totals (med sum per kernel): cur 5651 vs MEASURED5475; sum2 555.8 -> sum3 532.0 -> sum4 371.0; shared2 759.7 -> shlds2 430.6 (585 GB/s, save329); mm1l 642.9 -> mm1l8 415.8 (save227); mm7l1495.7 -> mm7l8 1430.1 total (mm7l8 1138.6 + remaining mm7l 291.5 for cols 2816; save65 only). ar 539, norm 444, score354, head307, pick179, value83, q67, conf65.
- REFUTED forecast 4900 long (best 4843.5, -56 off) and specifically sum3 estimate: sum3 saves only27 us long / -4 short; sum4 saves201 long/5 short, so J=16 stripes (32 WG/head) beat J=8 stripes; fewer groups/loop likely instruction/L2 tradeoff. 8-wave mm7l8 unroll4 saves only65 us over mm7l (not 400); mm7l8 unroll8 spills 8 B with amdgpu_num_vgpr(64) (1 VGPR spill), gate FAIL; unroll4 VGPR45 clean. mm1l8 does save227 (eh_proj 73->57, lc gate/up 65.5->44 x7).
- Correctness: whole6 dumps stored cache rows; strict stored-row verifier (no raised limit): case0 arm0 hidden 1.56e-6 conf 3.75e-7, arm4 hidden1.22e-6 conf4.09e-7; case1 arm0 hidden2.75e-6 conf1.16e-6, arm4 hidden1.93e-6 conf6.01e-7 (limits 2e-5 / 5e-5) PASS. Free-own diag hidden 2.4e-4 is FP16 cache ULP rounding (diag_short2: f32-vs-f64 free2.8e-4, same stored rows 5.34e-6).

## T21 (04:02) head2 CPU proof and unroll8 dead end
- head2 (ops/kernels/vj_hy41_draft_ops.hip): one 64-lane wave per vocab row loads full 256 B row contiguously (64 x u32), shuffle dot, 16 rows per wave x 4 waves = 64 rows/block, grid 4x (~632 blocks, 9.9 waves/CU), Best per block min id ties. Strict gate 17 VGPR, 20 SGPR, 32 B LDS, 0 scratch PASS. CPU emu PASS all 3 card vocab ranges, values equal reference, tie 40321. Program part buffer enlarged to 4x groups (scratch 2,770,176 B, test_program PASS). Address proof 6 arms PASS 18108 launches / 68436 addresses . whole7 queued: cur, best6 (sum4+shlds2+l8), best6+head2.

## T22 (04:22) WHOLE8 MEASURED (3 arms, short/long; tokens 7/7 all, cards bit-equal)
- MEASURED step_us median (short pos1 / long pos2048): cur 4582.3/5483.0; best6 (sum4+shlds2+mm7l8/mm1l8) 3979.2/4673.9; best6+head2 4615.2/5305.2.
- best6 confirms whole6 additivity: sum4 (556->371), shlds2 (760->433), mm1l8 (609->423), mm7l8 (1496->1137+287 remaining mm7l for cols2816); saves 603 short / 809 long vs cur.
- REFUTED head2: head2 430 us vs head 288 (+142), and pick 633 vs 174 (+459) because pick is a single thread scanning 4x parts (count 632 vs158, serial global loads). Total +636/+631 us. Cause: one-thread pick scan scales with part count; coalesced row-per-wave dot also pays shuffle reduction and more blocks. Do not retry without parallel pick reduction and lower row-loop cost.
- Long card0 best6 COST: mm7l8 1137, mm7l 287, shlds2 433, sum4 371, ar 495, mm1l8 423, norm 413, score356, head288, pick174, value85, q70, softmax57, conf?, silu?, append/embed small.
- Disasm of mm7l8 unroll4: 4 sequential global_load_dwordx4 each followed by s_waitcnt vmcnt(0) = one 16B load in flight; mm7l has 2 in flight. mm7l8p explicit double buffer VGPR50, LDS14336, bit-identical to mm7l8 CPU, fpcheck PASS; whole9 queued to measure.

## T23 (04:24) mm7l8p CPU proof and queue
- ops/kernels/vj_hy41_draft_l.hip adds vj_hy41_draft_mm7l8p (explicit nxt[4] load before consuming cur[4], 7 loop iters + final). Strict gate VGPR50 SGPR18 LDS14336 0 scratch text1968 PASS. tests/test_hy41_draft_l_emu.cpp: bitdiff=0 vs mm7l8 on all 8 shapes, relL2 <=5.05e-7 vs double; hy41_fp_check PASS (same rounding instructions/mode). Address check 6 arms PASS 18108 launches / 68436 addresses (addrcheck9). whole9 queued with cur / best6 / best6+pf, proof hy41-draft-mml8p baseline4674 forecast4424 refuted if <200us gain.

## T24 (04:30) WHOLE9 MEASURED + strict stored-row verify PASS
- MEASURED step_us median (short pos1 / long pos2048): cur 4581.6/5467.1; best6 3972.1/4673.9; best6+pf 3909.2/4622.6. Best pf gains 62.9 short / 51.3 long vs best6, tokens 7/7 all arms, cards bit-equal.
- Forecast 4424 long REFUTED: mm7l8p saved only 51 us, not 250. Prefetch made mm7l8 bit-identical (fpcheck PASS) and slightly faster; the 8-wave product is not limited by single load-in-flight after all (or scheduler still waits). Keep pf as a net whole-step win (both contexts) but product bandwidth remains ~394->? 1137 -> ~1086 us; 840 GB/s floor for 447.6MB is 533 us.
- Strict stored-row verify whole9 (work/verify_whole9.log, limits unchanged 2e-5/5e-5, light 480 MiB with BigW chunked float64): case0 arms 0/1/2 hidden 1.558/1.222/1.222e-6, conf <=4.089e-7; case1 arms 0/1/2 hidden 2.752/2.034/2.034e-6, conf <=1.159e-6; tokens 7/7 PASS. Whole8 arms1/2 also verified (work/verify_whole8.log) hidden 1.222/2.034e-6 conf <=5.778e-7 PASS.
- Remaining long best6+pf COST rank (~4.6 ms): products mm7l8+mm7l+mm1l ~1.8ms, attention sum+score+value+softmax+q ~0.85ms, ar exchange ~0.5ms, norm ~0.4ms, shared output shlds2 ~0.42ms, head~0.29ms, pick~0.17ms. Next structural targets: product column split with partials for few-group products; attach norm to sums; parallel pick reduction or keep head; fuse lc hidden norm/gate halves.

## T25 (04:4x) simulator pre-card: r16 and r2 products refuted; head3 compiler-identical
- Simulator (values right since 04:26) one-kernel harness tools/hy41_draft_sim.cpp, same 37.75 MB (2x3072 rows x3072 cols) shape as mlp gate/up launch:
  mm7l8p 64.50 us (arithm44 local64 loads11 memory66%; 96 groups = 2/unit); mm7l8 67.11; mm7r16 (global x) 154.5 us (loads55);
  mm7r16 LDS-staged x 125.7 us (barriers, all busy <37); mm7l8r2 row-pair 63.08 us (local64->35, arithm44->50, memory67, only -2% = tie).
- Consequence before card (no card run): row subtiles 16 do not work because barriers/global x loads; row-pair reuses x LDS but memory stays at 66% with only 96 groups. Products need more WGs (split columns) to raise memory occupancy; plan in NOTES.md (split-column products + decode-tail unique-read/fusion + exchange packing, ESTIMATE ~1000-1100 us).
- head3 (uint4 loads, same FMA order) CPU bit-identical to head and hy41_fp_check PASS, but strict gate TEXT 3576 B/VGPR24 same as head: compiler already emitted the same vector loads. Fewer instructions/tables rule holds: no card run.
- CPU emulator test_hy41_draft_l_emu: mm7r16/mm1r16 relL2 <=4.11e-7, mm7l8r2/mm1l8r2 <=3.16e-7 vs double; gate PASS VGPR 45/24/52/42, LDS 14KB/5.5KB/28KB/4KB, 0 scratch.

## T26 (05:12) S4 column-split product simulator + CPU proof
- ops/kernels/vj_hy41_draft_l.hip mm7lS4/mm1lS4: grid groups*4, 256 threads (4 waves x 64 row lanes), 4 column-part WGs each take strided 64-col chunks (c=j*16+part*4+wave), partials [part][m][row] written to s.d; fixed order p0..3 reduction in consumer. Strict gate VGPR62/32, LDS7168/1024, 0 scratch; CPU emu summed partials relL2 <=1.92e-7 M7 / <=3.82e-7 M1 (test_l13).
- Simulator 37.75MB mlp gate/up shape: mm7lS4 54.42 us vs mm7l8p 64.50 us (-15.6%, mem79/local76/arithm49, 4 groups/unit); r16/r2 refuted earlier. Products total ~1770 -> ~1493 gross save277, minus reductions ~100-270 net; not >=1000 alone. Refined plan in NOTES: 3-slot causal block (tail -632) + S4 products + lc hidden-half/norm fusion; no card run until bundle built and simulated.
- FFN 04:55 questions answered in NOTES; appended to ffn INBOX.

## T27 (05:20) WHOLE10 MEASURED: tail3 first three slots PASS; per-slot handoff MEASURED
- MEASURED step_us median (short pos1 / long pos2048): cur 4575.0/5474.0; best6 3880.7/4599.1; best6+tail3 3255.4/3975.5. tail3 saves 625.3 short / 623.6 long vs best6; forecast 630 us saving held (abs forecast 4044 vs measured3975.5 long; baseline run variance best6 4599 vs 4674).
- FLOP/account: skipping slots 3..6 removes 60 launches per card stamped+plain (503->383 address count), 127 kernels/card stamped; all first3 tokens 3/3 reference and cards bit-equal; hidden/conf crossarm identical to best6 first3.
- Strict stored-row VERIFY whole10 (work/verify_whole10.log, limits unchanged, light 480 MiB):
  case0 cur hidden1.558e-6 conf3.747e-7; best6 1.222e-6 /4.089e-7; tail3(3 slots) 1.222e-6 /4.089e-7 PASS
  case1 cur 2.752e-6 /1.159e-6; best6 2.034e-6 /5.778e-7; tail3(3 slots) 2.034e-6 /1.685e-7 PASS
- SLOTMEASURE (raw stamp timestamps, includes remaining stamp kernels ~1.28 us each; card0):
  best6 full7 before_end_us short 1015.4/845.3/678.1/508/340/170/0; long 1016.2/846.7/677.4/507/337/170/0 for slots0..6.
  tail3 before_end_us short 348.3/179.4/0; long 364.2/171.4/0 for slots0..2.
- Early handoff: with 3-slot draft step first token is known ~348-364 us before step end (stamp-based; ~310-325 us real kernel time after removing remaining stamp overhead), second ~171-179 us before end; with full 7-slot step slot0 ~1015 us and slot1/2 ~846/677 us before end. No host handoff write implemented yet; cost is one host-mapped uncached word write in pick (peer-wait window) + adapter.

## T28 (05:32) WHOLE11 MEASURED: wave-split ar2 REFUTED; chain table + accepted confirmation
- MEASURED step_us median (short/long): cur 4610.4/5483.4; best6+tail3 3263.3/3966.0; best6+tail3+ar2 3283.3/4002.3. ar2 slower +20 short / +36.3 long (forecast 247 saved) -> REFUTED. Cause: splitting send/recv into two wave groups doubles grid and total active threads; receiver waves spin on peers' sends while sender waves share same WG resources; the store-before-load ordering was not the main ar cost (PCIe x8 transfer + peer skew). Keep old ar; ar2 code unused.
- Verifier on whole11 dumps PASS (work/verify_whole11.log): cur hidden1.558e-6/2.752e-6 conf3.747e-7/1.159e-6; tail3(3) 1.222e-6/2.034e-6 conf4.089e-7/1.685e-7; tail3+ar2(3) same hidden/conf. (Tail3 arms must use --slots 3; slots3..6 conf untouched.)
- Chain table written NOTES + work/CHAIN.md: 127 real launches (address 383 = plain127 + stamped 127 launches +129 stamps); longest dependent chain 3117.0 us short / 3808.8 us long; sum kernels3284.3/4004.3; independent slack 167/195.5 us; measured step3255/3975; wall excess ~230 us. Independent-launch fusion alone max ~195 us; target1550 needs chain shortening (products/attention/shared/norm) too.
- Coordinator 05:31: new simulator version 8a40d2d72d96; rerun base AND new before comparing.

## T29 (round12) Chain sums, new-version simulator, bundle forecast (no card run)
- Chain long/short 3808.8/3117.0 us; 109 path launches; launch pay 109x2.9=316.1us; read floor path 1091.9us short (941.26MB)/1484.0us long (1279.18MB); exchange path 563.0us (12 ar487.7+3 pick75.4, payload floor4.7); residual compute/wait 1145.9us short.
- New simulator version 8a40d2d72d96 repeat: mm7l8p 70.77us vs mm7lS4 54.35us (-23.2%; old version64.50 vs54.42=-15.6). S4 CPU emulator summed partials relL2 <=1.92e-7/3.82e-7 PASS, strict gate 62/32 VGPR.
- Bundle forecast along short chain: S4 products fused reductions -370; lc/norm fusion -130; exchange cell packing4vals/16B -70; q/value/head restructure -150 => 2397us ESTIMATE. Independent launch-pair fusions list in NOTES; off-path slack max167us short.
- No card run this round per coordinator (report when forecast<=2400; no card job until plan in NOTES).

## T30 (06:22) S4 counter bug fix + whole-step CPU emulator proof PASS; HOLD blocks card
- whole13 timing 3017.6 short /3736.2 long INVALID (wrong result): S4 counter overlapped previous product partial floats. Fixed unique counters after max partial span; CPU test_l15 S4 outputs relL2<=3.82e-7 and counters zero; program10 scratch3.49MB PASS; addrcheck13 PASS; simulator new version mm7l8p70.77 vs mm7lS4 55.55us (-21.5%).
- tests/test_hy41_draft_emustep.cpp: whole 3-card draft step emulator, 5 layers x 2 consecutive steps, 127 launches/card per step, baseline best6+tail3 vs best6+tail3+s4, scratch NAN + counters zero, compares scratch(no partial/counter), embeddings, caches after every launch; PASS both steps no differing launch (work/emustep.log, 2m07 heavy).
- whole14 card job refused before queue: gpuq closed HOLD safety latch; recover dry-run refused-unknown systemctl timeout; hold_diagnose failed "[quote removed]". Asked owner.

## T31 (06:28) B part: lc hidden norms precomputed once (NormS), whole-step emulator PASS; HOLD remains
- ops/kernels/vj_hy41_draft_ops.hip normS (NormSKA struct): strided row norm writes 7 hidden norm rows directly into lc_pair[m][0:D] at stride 2D; one launch grid7 replaces 3 hidden-norm launches for tail3; lc embed norm writes pair[m][D:2D], lc mm reads pair[m] contiguous 2D. Gate normS VGPR14 SGPR24 LDS1024 PASS.
- CPU emulator normS strided relL2 5.82e-8 and stride holes untouched (work/emu10.log); program audit scratch3.66MB PASS (program11.log); address proof 9 arms 24246 launches /100554 addresses PASS (addrcheck14.log; tail3 arms now 377 stamped+plain =125 real launches).
- Whole-step CPU emulator best6+tail3 vs best6+tail3+s4 with NormS: PASS step1 all125 equal, step2 all125 equal, no differing launch (work/emustep10.log, 2m04 heavy).
- No card run: gpuq still closed HOLD safety latch since 06:09:56; recover dry-run refused-unknown, hold_diagnose failed (systemctl timeout; safety monitor did not write this hold, may be person-set). Awaiting owner/coordinator.

## T32 (round15, 06:34) HOLD still closed; normF experiment discarded on CPU
- GPUQ remains `closed: HOLD: safety latch` since 06:09:56; recover --dry-run refused-unknown (systemctl timeout), hold_diagnose failed "[quote removed]". No card job possible; whole14 never ran. Asked owner/coordinator; no cards touched.
- Tried fused post_norm+mlp_norm NormF kernel (5 launches saved): CPU emulator comparison vs double failed (relL2 x=23.9, res=20.5, normed=0.538) with x/res first elements matching; investigation incomplete before timeout, so kernel/program change reverted to committed NormS state (HEAD 2073e274). No card claim.
- NormS/S4 whole-step CPU emulator proof remains PASS (work/emustep10.log: two steps, 125 launches/card each, all equal, no differing launch); proof hy41-draft-s4 gate PASS 300us; address proof 24246/100554.

## T33 (round16, 07:0x) NormF fused post+MLP norm CPU proof; HOLD root cause is gpuq-safety crash
- Implemented `vj_hy41_draft_normF` (ops/vj_hy41_draft_ops.hip, NormFKA 56 B; strict gate VGPR19 SGPR42 LDS1024 scratch0 TEXT1612 PASS), emitted only when DraftBinding.normf via arm sw.normf; saves 5 launches per draft step (one per layer). Fixed previous NormF failure with explicit barrier after reading each sum result (shared-lds race); now bit-identical to sequential norm+norm and relL2 4e-8..8.7e-8 vs double at M=7/1 n=3072/1024 (work/emu_normf.log); hy41_fp_check PASS (work/fpcheck_normf.log).
- Whole-step CPU emulator tests/test_hy41_draft_emustep.cpp extended to 3 arms (baseline best6+tail3 vs +s4 vs +s4+normf; 125/125/120 launches) two consecutive steps, all scratch(excl partials)/embeddings/caches equal after every launch PASS (work/emustep11.log); program12 PASS; addrcheck15 PASS 11 arms x 2 cases x 3 cards x stamped/plain = 28590 launches/119778 addresses (negatives rejected).
- Cards still on HOLD since 06:09:56. Root cause found: gpuq-safety (broker.py safety()) wrote HOLD after its 3 s `systemctl is-active guards` call timed out under load average 61 (attn's `emu_scan` ~16 cores since 06:05); HOLD content is the TimeoutExpired text. hold_diagnose.py --release fails on the monitor-authorship check because journald ingested the systemd unit lines at 06:10:38 (> hold_time+15s), outside its history() window; gpuq recover refuses-unknown on the unknown latch text. gpuq-safety.service is failed (Restart=no); gpuq-recover.timer skips while HOLD exists. Hardware checks fine; cards untouched. Asked owner/coordinator to fix window or approve `--owner-approved`.
- Proof `proofs/hy41-draft-normf` (baseline 3255 forecast 3215, +40 us ESTIMATE 5x8; refuted if <20 us at pos1/pos2048 or verify fails) and updated `proofs/hy41-draft-s4`; card job whole15 (5 arms incl normf/s4/normf+s4, short+long, dump) attempted after commit; no card measurement unless queue opens.
- whole15 attempt (06:59:39, commit 8f26c52d): card_gate PASS 340 us claimed; gpuq refused `closed: HOLD: safety latch` rc=1 sec=0, no kernels, work/cards/whole15.log; explained 06:59:53. Still need owner/coordinator to clear HOLD (gpuq-safety wrote latch after systemctl timeout; hold_diagnose journal window misses ingested lines).

## T34 (round17, 07:1x) normv/normFv vectorised norms (CPU proof; HOLD still closed)
- New kernels `vj_hy41_draft_normv` / `vj_hy41_draft_normFv` (float4 loads/stores, 64-lane wave shuffle + 4-wave barrier reduction, one barrier/sum vs scalar 8-barrier tree); strict gate PASS VGPR 20/27, SGPR 26/29, LDS 16/32, 0 scratch, TEXT 1112/1372. Same per-element arithmetic; only reduction order changes. Arm sw.normv; 21 launches switched; NormS unchanged.
- CPU: emu normv add+sum relL2 2.68e-8..6.46e-8, normFv bit-identical to normv+normv <=8.64e-8 (work/emu_normv.log); fpcheck PASS both vs norm (work/fpcheck_normfv.log); emustep12 4 arms B/S/N/V 125/125/120/120 launches x 2 steps x 3 cards all equal after every launch PASS; program13 PASS; addrcheck16 PASS 13 arms 33024 launches/139212 addresses.
- Proof `proofs/hy41-draft-normv` (baseline 3255 forecast 3150, 21x5=105 us ESTIMATE; refuted if <60 us or verify fails). whole16 7 arms; attempted after commit. HOLD unchanged since 06:09:56; load avg ~61 from attn emu_scan; cards untouched.
- whole16 attempt (07:12:13, commit d714d634): card_gate PASS 445 us claimed; gpuq refused `closed: HOLD: safety latch` rc=1 sec=0, no kernels, work/cards/whole16.log; explained 07:12. Needs owner/coordinator to clear HOLD.

## T35 (round18, 07:2x) 64-byte line exchange (CPU proof; HOLD still closed)
- Replaced 16B 3-float cells with 64B lines (15 words + check over all 60B + tag, same arithmetic as split core/hy41_line.hpp): new ar 23 groups/256 (4 lanes/line, quad XOR check, wave_and spin + 0.2s timeout), pick one line; old cells kept as `_cell` names for baseline arm sw.lines; shared inbox BO max size; check_launch_plan validates both (grids, 64B/16B alignment, extents). Strict gate PASS ar 31/44/3504, pick 32/32/2068, cell 20/36/1840, 8/27/992 (all 0 scratch).
- CPU: test_ex line sum 128/21504 exact + relL2<=1e-6, torn/wrong-tag rejected status1 zeroed, pick exact/tie/pack/failure, cell baseline exact (work/test_ex_line.log); emustep13 PASS 4 arms x 2 steps x 3 cards; program14 PASS; addrcheck17 PASS 15 arms 37458 launches/158646 addresses.
- Proof proofs/hy41-draft-lines baseline3255 forecast3190 65 us ESTIMATE (13x5); whole17 9 arms attempted after commit; HOLD unchanged; cards untouched.
- whole17 attempt (07:28:45, commit 9eb29ca9): card_gate PASS 510 us claimed; gpuq refused `closed: HOLD: safety latch` rc=1 sec=0, no kernels, work/cards/whole17.log; explained 07:28. Needs owner/coordinator clear HOLD.

## T36 (round19/26, 08:5x) Attention head sharing scoreH/sum4H (CPU proof; HOLD still closed)
- Long-context head sharing kernels: scoreH HScore=4 VGPR61 LDS0 TEXT1852 PASS(5-wave); sum4H HSum=3 VGPR64 LDS7168 TEXT2488 PASS(5-wave) (H=4 failed 71>64). Grid ceil(nh/H)*blocks; used only n_pools>=128. DERIVED duplicate reads at pos2048: keys 131->36 MB, values 116->42 MB.
- CPU: scoreH bit-identical to score, sum4H bit-identical to sum4 at nh=1,2,9,10 np=3..515 (work/emu_hshare.log); hy41_fp_check PASS both (work/fpcheck_hshare.log); emustep14 PASS 4 arms x 2 steps; program15 PASS; addrcheck18 17 arms 41892 launches/178080 addresses PASS.
- Proof hy41-draft-hshare baseline3975(long) forecast3825 150 us ESTIMATE (5x30; refuted if <80 us at pos2048); whole18 11 arms attempted after commit; HOLD unchanged; cards untouched.
- whole18 attempt (08:52:52, commit f9d69677): card_gate PASS 660 us claimed; gpuq refused `closed: HOLD: safety latch` rc=1 sec=0, no kernels, work/cards/whole18.log; explained 08:53. Needs owner/coordinator clear HOLD.

## T37 (round27, 09:1x) S4 variants refuted in simulator; normSv strided twin (CPU proof; HOLD still closed)
- Simulator (version 8a40d2d72d96, 37.75MB rows6144 cols3072, base mm7lS4 55.33-55.55 us): S4g global-x 139.19us REFUTED; S4p row-pair 58.29us vs55.33 REFUTED (local36 vs75, memory69 vs73, groups half); S4r k-rotation 62.33us (full unroll 77.38) REFUTED. Reverted l.hip to 32c59661.
- New vj_hy41_draft_normSv strided twin of normv for NormS in ops.hip (gate PASS VGPR16 SGPR24 LDS16 TEXT840); sw.normv maps NormS to normSv (22nd normv launch). CPU: normSv relL2 5.94e-8 vs double, bit-identical to normv rows, holes untouched (work/emu_normsv.log); fpcheck PASS (work/fpcheck_normsv.log); emustep15 PASS 4 arms x2 steps x3 cards incl normSv V arm; program16 PASS; addrcheck19 17 arms 41892/178080 PASS.
- Proof hy41-draft-normv updated baseline3255 forecast3145 110us ESTIMATE (22x5); whole19 11 arms attempted after commit; HOLD unchanged; cards untouched.
- whole19 attempt (09:27:16, commit 6c4946e4): card_gate PASS 665 us claimed; gpuq refused `closed: HOLD: safety latch` rc=1 sec=0, no kernels, work/cards/whole19.log; explained 09:27. Needs owner/coordinator clear HOLD.

## T38 (round28, 09:3x) Parallel local pick pickp (CPU proof; HOLD still closed)
- New vj_hy41_draft_pickp block256: 256-thread coalesced scan of parts[count] + fixed Best[256] tree (max value, tie lower id) then same line exchange; bit-identical result to pick (count1/158); strict gate PASS VGPR32 SGPR32 LDS2048 SCR0 TEXT3204. Arm sw.pickpar with lines; old pick/pick_cell kept.
- CPU: test_ex_pickp pick and pickp exact incl failure/torn line; emustep16 PASS 4 arms x2 steps x3 cards; program17 PASS; addrcheck20 PASS 19 arms 46326 launches/197514 addresses.
- Proof proofs/hy41-draft-pickpar baseline3255 forecast3210 45us ESTIMATE (3x15; refuted if <25us vs lines arm); whole20 13 arms attempted after commit; HOLD unchanged; cards untouched.
- whole20 attempt (09:47:07, commit 01197295): card_gate PASS 710 us claimed; gpuq refused `closed: HOLD: safety latch` rc=1 sec=0, no kernels, work/cards/whole20.log; explained 09:47. Needs owner/coordinator clear HOLD.

## whole21, 12-25 11:50, one load, 41 alternating steps (forecast -> MEASURED, us, position 1 / 2048)
| arm | 1 | 2048 | step against the arm before |
|---|---|---|---|
| best6+tail3 | 3228 | 3942 | |
| best6+r3 | 2516 | 2959 | -712 / -983 |
| +s4 | 2482 | 2923 | -34 / -36; simulator promised far more (3-row products 880 simulated incl. tail, 1169 stamped on the card): cause open |
| +normv | 2316 | 2763 | -166 / -160 (proof said 110) |
| +normf | 2294 | 2740 | -23 / -23 (proof 40) |
| +headp | 2264 | 2709 | -30 / -31 |
| +hshare | 2264 | 2868 | 0 / +159 REFUTED: 4 heads one after another in few groups; simulator had 158 against 103 us a layer |
Bundle: forecast 2300 / 2800, measured 2264 / 2709 (miss 2 to 3 %).

## Draft model in the engine (12-25)
| run | result |
|---|---|
| loop1 | rc 1, module folder without SHA256SUMS, nothing ran |
| loop2 | text equal, draft step 2354 to 2401 us; slots 2/3 INVALID (start rows 1 to 6 zero instead of the mask token); rc 75 heat stop |
| loop3 | rc 0. Text equal on 3 texts; accepted of 3: tool 1.968, code 2.095, en 1.698; draft 2389/2349/2345 us; 5 exceptions against the reference, exactly at the limit |
