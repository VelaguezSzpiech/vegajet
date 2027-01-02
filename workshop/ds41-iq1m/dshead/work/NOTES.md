# dshead HANDOVER to dspark (coordinator UPDATE 100, 2026-12-25 00:25; lane dshead ended)
Read this first; all paths under /srv/dev/projects/ds41-iq1m/dshead.

## Proven / card results in hand
- **Tp3Head joined loop (draft2, commit cldraft d14c42bd using head af8f5bde, real S weights):**
  code1 `SPEC-EQUAL dspark-depth-5 equal=96/96 PASS`; 95 tokens, 23 steps, 4.130 tok/step,
  11.914 ms/token (83.9 tok/s with draft vs plain 44.8). Draft cost per draft: enqueue 171 us,
  wait **2385 us** (body TP3 measured 1782 us -> head+submit ~603 us); commit 1166 us over 29
  prompt calls. Prose not reached: run stopped at prompt step 0 check `commit is not contiguous`
  (cldraft state reset, commit c4b6a35e "reset the drafter before every arm"; not a head token
  mismatch). Real card logs: cldraft/work/cards/draft2.log; this lane's own log: work/TRIALS.md.
- **Tp3Head exact path (committed af8f5bde + 2c5f5af8 + packed compat aec5968f/083b2de1):**
  norm 12.35 us; filter22 total 371.51 us (approx raw 284.05 / packed 287.38, sel 24.49,
  exact_cand ~40, cand_topk ~12.5); exact_bias v2 16.92 us x5=84.6; chain_row 5 launches 237 us
  (one 5-row launch old kernel 211.44 us; one-card pass-only 66.3 us); confidence ~10 us.
  KFD 17-kernel small-row grouped 463.56 us (kfd16). All parity PASS incl packed layout:
  crow0, exact_bias0, filter_packed exact3.15e-7/top256/coverage PASS, approx_packed bound0.179.
- **Real head weights pack/bias tables**: /srv/ai/work/ds41-1214-dspark-q3; bias tables
  dshead/work/tables/bias_card{0,1,2}.bin (66,191,360 B each); output.weight shared from S
  (rows 43094/43093/43093, row offsets 0/43094/86187; packed_q5=1 for clmega dense loader).
  Tp3Head::expected_bytes per rank 158,355,456 (r0) / 158,351,360 (r1/2); load asserts.
  head_real harness work/head_real/head_real.cpp fixed to load vj_kfd_base.hsaco; NOT run.

## NEW candidate (committed this round, NOT wired, NOT card-tested)
- Proof: `src/proofs/draft-head-interval-chain/{PROOF.md,proof.json}` (Written before code;
  forecast head ~716 -> 480-510 us, -205..-235 us/draft; refuted_if chain_iv >170 us 3-card or
  saving <120 us or any token/fallback mismatch).
- Kernel: `vj_ds41_dspark_chain_iv_m5` in ops/kernels/vj_ds41_dspark_head.hip; ABI `ChainIvArgs`
  (128 B, same slot size) in .hpp: interval chain over cand_build rows (~273/token/card) + 256
  bias-table rows per row; base intervals from approx `logits` and lower bound `logits_L`
  (U=approx+(approx-L)+1e-5(1+|a|)); bias exact via warp_dot_head; T=selthr+min_bias; local/
  global fold tracks best lower id, top-2 distinct upper ids, max T; certified iff loW >
  max(T, other_hi); else counted fallback scanning approx logits (same contract as old chain).
  BAR0 summary 32 B at payload +8 MiB (needs 192 B; load check updated? NOTE: Tp3Head load
  currently still checks `kChainPayloadOffsetBytes+96`; update to +kChainIvPayloadBytes before
  wiring!), flags in existing 12288..13247 tail. Only bid0 tid0 folds; other blocks spin on work
  dec[3] release tag (removes 5 broadcast grid barriers); skips self writes; payload slots
  alternate row&1 to avoid overwrite races; fallback uses the other slot/epoch+1.
  Also changed shared work layout constants (kChainPartsWords = 64*8=512, counter/dec/clean/tok/
  flg offsets shifted; new kChainSelfOff, kChainCountsOff, kChainLthrOff, kChainCtrlOff;
  kChainWorkWords now 556 words = 2224 B, still rounds to 4096 so expected_bytes unchanged).
  Old chain kernel still compiles/passes with new offsets; old Tp3Head path untouched.
- **Resources/gates**: strict gate PASS `chain_iv 61 VGPR 70 SGPR 1148 LDS 0 spills text 11240 B`
  (work/gate_iv_strict.log); compiler gate VERIFIED_1TO1 (work/gate_iv_compiler.log,
  work/obj_iv/vj_ds41_dspark_chain_iv_m5.json); hsaco work/obj_iv/vj_ds41_dspark_head.hsaco
  sha256 1bdfe220b5a8574d7c85c3d8709fc7d4f6c6a0e459b898bd6bd413c099bfb613, SHA256SUMS written.
  CPU probe PASS work/cpu_iv.log (interval fold 2000 trials cert552/fb1448 PASS). Probe source
  tools/ds41_dspark_head_probe.cpp extended with chain_iv exact/forced/wide-interval + b=8/16/32
  timing arms; binary work/obj_iv/head_probe_hip built. KFD probe NOT yet updated for chain_iv.
- **Next exact steps**:
  1. Run one-card exact check (allowed `-m exact` for dspark; timings not a gain):
     `VJ_LANE=dspark bash /srv/dev/projects/ds41-iq1m/card.sh -d "Validates interval-chain draft tokens, forced fallback and wide-interval behavior on synthetic logits" -m "exact: validate interval-chain tokens and fallback on synthetic head logits" NAME -- /srv/dev/projects/ds41-iq1m/dshead/work/obj_iv/head_probe_hip --tp3 /srv/dev/projects/ds41-iq1m/dshead/work/obj_iv /srv/dev/projects/ds41-iq1m/dshead/work/obj_filter`
     (Check preflight: new program after 00:20 may need obj/hsaco_gate.*o beside it; copy work/buildgate/vj_hsaco_gate? Actually preflight checks "code-object gate" string; standalone probe lacks it; verify before queue.)
  2. Update `tools/ds41_dspark_chain_kfd_probe.cpp` to launch chain_iv with candidate lists/counts
     and selthr written into work offsets; test 3-card tokens/forced fallback and b=8/16/32 timing;
     then wire `Tp3Head::run` to 7 kernels/rank: norm, quant, base_approx, topk pad=1 (out_thr =
     work + kChainLthrOff*4), cand_build (counts = work + kChainCountsOff*4), chain_iv (one launch
     all 5 rows, args counts/selthr ignored), confidence. Drop exact_cand/cand_topk/exact_bias
     launches for this path. Update Tp3Head load pbytes check to `+kChainIvPayloadBytes` (192).
     Keep old path switch until card parity; then remove/retire.
  3. Real check: fix head_real (moddir raw path; loads vj_kfd_base) or run joined cldraft/dspark
     loop on code1+prose1; verify ids vs head_ref and confidence <=1e-4 and fallback rate printed.
  4. Speed claim goes to clmega combined run / clint merge (card_gate -p cannot pass draft_head
     because merge_gate ready requires prove/ram-prove on model; draft RAM model has no draft term;
     follow coordinator ruling or bundle in combined run).
- **Card gate status**: new card.sh/card_gate (UPDATE97-100): -p needs committed proof passing
  merge_gate (ready=True demands prove/ram-prove -- model has no draft term) + cpu_check log/
  none + >=200 us history; -m exact allowed for dspark/dshead/cldraft; after failed run must
  `card.sh explain NAME "cause"`; max 1 waiting job/lane, <=3 finished runs/hour. A failed
  -m/-p attempt is in GATE-REFUSALS.tsv but no CARD-LOG failed run. UPDATE 100 ends dshead;
  handoff to dspark.


---

# dshead notes (round 5 continued)

## Card runs
- head11: chain wave-count fix PASS tokens 1/1 fallback, forced 5/5; union 274 us; pass-only 119 us b60; forced5x 885 us b60.
- head12: pass-only b60 119.5, forced 884.5; diagnosed grid barriers + fallback occupancy.
- head13: blocks sweep pass-only 89-121 us (min b32 89), fallback b60 885 (177 us/row), topk 66.4 us b64.
- head14: one-barrier per-row reduction: pass-only min 66.3 us b32; forced5x b60 1055 (211 us/row); topk 63.8 min/66.4 med b64; base 564.7 us; tokens/fallback PASS.
- Table c: complete 3 cards 66,191,360 B each; 98 s; 8 sampled tokens/card x 3 cards vs torch 8/8 exact each.
- Real fallback rate CPU: code1 0/480, prose1 10/480=2.08% (live 3/260=1.15%), in 0/40; per position prose all 0,1,3,3,3 /96; live 0/96,0/70,1/45,0/30,2/19.

## Next
- Base Q5_K 564.8 us (largest block); reply sent to attn/work/INBOX.md asking for Q5_K layout/loop. Head-only repack allowed.
- Chain: reduce fallback cost (211 us/row vs 26 floor) and multi-card BAR0 fold + prebuilt submission.

## Round 5 continued: multi-card BAR0 chain PASS
- dshead-kfd4.log: 3-card KFD probe PASS. normal trial fallbacks 0/0/0, forced trial 5/5/5, tokens equal CPU full argmax across 1536 words on all ranks; evicted_ms0.
- Chain ABI 128 B (peer_desc -> uint64[6]); 58 VGPR,104 SGPR,0 spills,1852 LDS,text6032, class tiled. Probe needed vj_kfd_base.hsaco+SHA256SUMS and core_hsaco_gate rebuilt from current table.

## Round 5 final: integrated pipeline + 3-card chain timing
- kfd5.log: one submit_group (norm->q5k->topk->chain) PASS: norm rel<1e-6, topk exact on downloaded GPU logits, chain tokens=CPU full argmax across 1536 words all ranks, evicted0.
- kfd6.log: 3-card chain per draft: b16 217.2, b32 211.3 (min203.1), b48 213.9, b64 219.7 us. One-card pass-only 66.3 us b32 -> ~145 us is 5 BAR0 exchanges (~20us each) + 5 extra broadcast barriers (~8us each).

## Round 6: bounded filter pipeline for exact top-256 base logits
Goal: replace 565 us exact Q5_K base + 67 us topk with exact top-256 via bounded int8 approximation and exact candidate refinement.
- Proof first: proofs/draft-head-base-filter/PROOF.md (draft path; UPDATE 46 "Proof: none" + arithmetic).
- Two-digit int8 x quantization (s=max/124; a=rint(x/s), b=rint((x/s-a)*128); |resid|<=s/256); bound eps=(1.01/256)*sqrt(cols)*||w||_2*s + 1e-4(1+|approx|). Precompute per-row sqrt(cols)*||w||_2 from exact Q5_K weights.
- Kernels added in vj_ds41_dspark_head.hip: quant_x_m5, base_approx_m5 (8 lanes/row, one 32-weight group/lane, 32 rows/WG, v_dot4_i32_i8, staged padded xq LDS, writes approx and L buffer and zeroes per-token counts), cand_build_m5 (per-token candidate lists), exact_cand_m5 (per-token blocks, LDS x sharing, 8 candidate rows/WG), cand_topk_m5 (one block/token, 64-bit key, parallel 256-bin scan). Existing topk_m5 scan also parallelized (67->32 us).
- Card results:
  filter1: 1-digit x, L1 triangle bound refuted (count42905, tail5012us); approx374us;ISA showed serialized loads.
  filter2: exact row L2 bound+load reorder: approx318us, count38595 (L2 one-digit bound still ~1 sigma); refuted.
  filter3: 2-digit x: bound PASS max ratio0.0274, count1347 union, exact rel3.3e-7, top256 PASS; approx434us old staging, tail506us.
  filter4: uint4 staging + per-token exact LDS shared: approx321us; sel244us, cand6.6, exact81.9, topk76.7, total732us.
  filter5: topk on L buffer + per-token lists: sel67us, cand15.9, exact41, cand_topk68.7, total513.9us.
  filter6: parallel warp-scan 256 bins in topk/cand_topk: topk m5 32.3, sel38.8, cand15.9, exact43.4, cand_topk9.3; total430.5us vs old base+topk607-645us; all parity PASS, evicted_ms peak logs 0.
- Pending card: filter7 (branchless padded staging + b128 LDS store; text approx 4828->3456B, VGPR58, strict+compiler gates PASS) and topk blocks sweep 8/16/32/64.

## Round 8-9 (2026-12-24 evening): b128 staging, filter8, KFD pipeline, approx9
- Merged iq1m/main 9662e00f -> 8809307c; regenerated work/buildgate/generated/hsaco_gates.inc
  (old generated table silently rejected new kernels: kfd7 failed load; kfd8 loaded after regen).
- filter8 (card 2, work/cards/dshead-filter8.log): branchless padded x staging + true
  ds_read_b128 via W4S/F4S address_space(3) vector loads (57 VGPR, 0 spills):
  approx 330.19 -> 305.66 us (min 305.09), total filter 409.78 us (min 407.70) vs old
  base+topk 607.40 us; quant 12.04, sel 38.29, cand+zero 15.85, exact 40.91, cand_topk 15.29.
  All checks PASS: bound max_err/eps 0.0274, counts 273/268/273/277/272, exact_cand_rel 3.15e-7,
  top256 IDs PASS max_rel 6.72e-7, coverage PASS; one-card chain PASS.
  Committed filter8 state as 3aad1a09 (Proof: none new draft path).
- KFD probe kfd8 (cards 0,1,2, work/cards/dshead-kfd8.log, obj_final):
  - 3-card chain PASS: normal 0/0/0 fallbacks; forced 5/5/5; tokens match CPU exact on all ranks.
  - chain3 timing per draft: b16 219.9, b32 247.7, b48 216.4, b64 231.9 us.
  - integrated filter->chain pipeline: counts 261/258/260/263/259 per card, flags=0;
    8-kernel grouped submission on the tiny 512-row synthetic probe 377.08 us median.
  - pipe topk mismatch was a CPU-reference bug in hk_row_dot (used block-global group instead of
    block-local group; fixed in probe source after run); GPU tokens reference invalid until rerun.
  - key exactness gap: chain score for bias-table candidates and full fallback reads dense
    `logits` = approx base, not exact. Base top-256 pairs/threshold are exact from exact_cand.
- CPU real-data exactness margin study (work/tmp/chain_stats.py, S output.weight + captured
  in_code1/in_prose1 x, 480 rows each, eps = head_eps):
  - in_code1: 0/480 bound fallbacks, 0/480 interval ambiguity.
  - in_prose1: 10/480 bound fallbacks (2.08%), pass path 2/470 interval-ambiguous (0.43%),
    fallback interval certifies 9/10, 1/10 ambiguous => 3/480 rows (0.63%) not certifiable by
    interval alone. Bias winner appears in 2/20 sampled rows, both with margin >1.3.
  - Plan: interval chain (base pairs exact, bias candidates [approx-eps,approx+eps], hash lookup
    for duplicate ids) can certify exact winner without exact bias dots for ~99.4% rows; remaining
    ambiguous rows need counted full step or exact dot path. Needs fold of exact/interval summaries
    across 3 cards; chain currently at 104 SGPR (maxs97) so watch spills.
- approx9 (uncommitted draft, compiled work/obj_approx9, strict+compiler gates PASS):
  pre-scaled sum in quant_x (saves min multiply), integer two-digit combine `128*da+db` with
  one cvt, `head_codes` high bit via `v_alignbit_b32` rotate. Loop 257 -> 234 instructions
  (190 -> 164 vector ops), VGPR 57 -> 52 (still 4 waves/SIMD), LDS 20 b128 unchanged.
  Forecast 305.7 -> 275 us; filter9 card run launched on card 2 (pending).
- 2-row/lane prototype (v9_2row) halves LDS x reads but spills 22 (64 VGPR) and breaks; drop.
- v9d digit-split variant 50 VGPR still 4 waves; forcing 5 waves spills 5. Keep 4-wave 52-VGPR.

## Round 9 continued: exactness, filter9, hold
- filter9 MEASURED (card2, work/cards/dshead-filter9.log): approx 299.64 us (29.16 min), total
  402.72 us (min401.30) vs filter8 305.66/409.78 and old 606.17. All parity PASS. Forecast 275
  was +8.9%; corrected model: issue cut 26 ops only saved 6 us => kernel is LDS/latency/barrier
  bound (LDS floor 169 us, HBM ~197 us with 192B/block sectors, issue ~171). Next: double-buffer
  x staging (v10 one barrier/block, 61 VGPR 4 waves) planned test; or reduce VGPR<=48.
- Exactness gap fixed structurally: added vj_ds41_dspark_exact_bias_m5 (exact Q5_K dots for the
  256 bias-table rows of each chain row, overwrites dense logits; 31 VGPR 0 spills 1188 B text)
  and chain_m5 row_only mode (launches 5 x exact_bias + 5 x chain_row = 17 kernels per card,
  one subgroup; BAR0 epochs unchanged). Pass path fully exact; fallback still scans dense approx
  (counted, measure hits). Gates: strict gate 11 kernels PASS, all compiler gate VERIFIED_1TO1.
  KFD probe hk_row_dot CPU-ref bug fixed (block-local group); probe updated for 17 kernels.
- Blocked for card test: at 20:22 gpuq closed HOLD safety latch (TRIPPED <pci-45> telemetry loss);
  gpuq recover -> EBUSY; hold_diagnose --release -> could-not-check EBUSY. Reported to
  main/work/INBOX.md. No card run possible until coordinator/owner clears.

## Round 10 (reboot, cards back)
- Merge iq1m/main 26c75802 -> 8aa8652f; SKILLS.txt reset for round 10.
- approx10 (v10 double-buffer sxq/ssum, drop top barrier, 61 VGPR, 12.8 KB LDS,
  one barrier/block): card2 work/cards/dshead-filter10.log approx 289.08 us
  (299.64 -> -10.56), total 389.37 (402.72 -> -13.35) vs old 606.23; all parity
  PASS; peak 46C. Forecast 270 off +7% (corrected).
- exact_cand2 (barrier-free 32-lane/candidate geometry, 45 VGPR text1172B):
  built work/obj_next2, strict+compiler gates VERIFIED_1TO1; card run
  dshead-filter11 queued on card1; forecast 40.9 -> 14 us, total -> 375.
- kfd10 (17-kernel exact_bias+chain_row pipeline, obj_exact) queued 3 cards;
  dshead-filter11 queued card1.
- exactcand2 (barrier-free 32-lane direct-x) REFUTED: filter12 exact 42.81 us vs old
  40.9 (+1.9): direct x reread 27MB L2 vs old 3.4MB staged. Reverted.
- skipemit: threshold-only topk (TopkArgs.pad=1) skips emit/equality pass; filter12
  sel 38.73 -> 24.32 us (-14.4), total 374.63 (combined with refuted exactcand2).
  Gates strict+compiler PASS (topk 22 VGPR 64 SGPR). Clean filter14 queued obj_skip.
- v11 b64 x-load variant: compiler merged ds_read2_b64, VGPR 63, not beneficial; dropped.
- filter13 ran stale head_probe_hip (copied obj_exact binary, pad=0): sel38.61 total392.26; no decision.
- filter14 (obj_skip rebuilt probe, skipemit only) canceled in queue; skipemit result stands from
  filter12 PASS (sel24.32, -14.4us) + filter13 confirms approx10 total ~392 without skipemit.
- kfd10 (20:45) ran OLD 8-kernel probe binary from obj_exact against new hsaco -> mismatch expected;
  rebuilt obj_exact probe to 17 kernels (exact_bias + 5 chain_row). kfd11 at 20:59 failed launch:
  "gpuq: card 0 VRAM not drained (requires under 512 MiB)" (program did not start; requeued kfd12).
  kfd12 canceled at round end because queue behind main cap315 x1200b + dspark + astra.
  NEED: run dshead-kfd13 (obj_exact 17-kernel exact pipeline on cards0,1,2) when queue is short.
- Round 10 committed: 70888951 (approx10 289.1/389.4), f4e053ac (skipemit sel24.3);
  approx9/chain exact_bias commit 9194f8aa from round9/10 boundary; merge 8aa8652f.
- Next: (1) card-run kfd13 exact pipeline; (2) commit/verify skipemit-only clean total;
  (3) base approx still 286-291us vs floors LDS169/HBM~197/ALU171: gap ~90us;
      v11 b64 loads compiled to ds_read2_b64 63 VGPR no gain (dropped); need occupancy
      (<=48 VGPR ->5 waves) or LDS read reduction (2 rows/lane spilled) or wait hiding;
  (4) chain exact_bias timing/17-kernel overhead to measure; fallback counted hits measure.

## Round 11 (21:04-...)
- Merge main no-op (main 26c75802); SKILLS refreshed.
- Exactness test kfd13 queued (cards012, obj_exact 17-kernel probe) behind main/astra/dspark.
- v13 prototype test in filter15 (card2, log work/cards/dshead-filter15.log):
  * base_approx nontemporal glc+slc weight loads: 376.26 us vs 289.08 -> REFUTED +87us
    (loses L1 multicast/coalescing for 8 lanes sharing row lines). Reverted.
  * exact_cand double-buffer xlds: 40.93 us vs 40.91 -> NO GAIN (barriers hidden). Reverted.
  * skipemit confirmed sel 25.10; filter total 459.14 only due approx regression.
  * left source clean at f4e053ac; proofs updated with refutations.
- kfd13: 17-kernel probe ran, pipeline tokens mismatch printed but debug (kfd14) shows all token rows/ranks equal CPU;
  failure was probe topk value tolerance 2e-5 per-value at logits ~40 (IDs/threshold exact; diffs 7e-5 rel FP32 vs double).
- kfd14 (obj_exact2, flags accumulation + debug prints): all 5 rows/3 ranks tokens exact CPU (1035,348,479,685,98);
  flags0, evicted0; direct chain tests PASS; exact_bias dense check max_abs1.02/1.13/1.27 on synthetic mag~1e4
  (FP32 lane order vs CPU double); topk IDs exact; probe tolerance relaxed to 5e-4.
  Chain kernel now accumulates fb_count across split row kernels (61 VGPR, 0 spills, 6244 B text, gates PASS).
  kfd15 queued for clean PASS + exact_bias/chain_row timing arms.
- Committed 23b31066: exact chain pipeline tokens match CPU on all rows/ranks (kfd14), chain_m5 accumulates fb_count across split row_only launches, probe tolerance 5e-4 + timing arms. kfd15 requeued twice behind 10+ 3-card jobs and was canceled at round end; rerun next round for PASS log and exact_bias/chain_row timing split.

## Round 12 (2026-12-24 21:31-...)
- Mandatory: read skills.list + wrote work/SKILLS.txt (11 lines sha256/path/rule). main 26c75802 merged (no-op).
- exact_bias_m5 v2: split each of 256 candidates over 4 warps (128 blocks x 8 warps = 1024 warps),
  2-deep weight prefetch, LDS 4-partial reduce. Strict gate 53 VGPR/30 SGPR/40B LDS/0 spills/1788B text;
  compiler gate VERIFIED_1TO1. filter16 card2 (43,094-row synthetic Q5_K): single row0 launch 17.22 us
  median (min 16.79, includes sync) vs v1 ~42.5 us/row; parity vs old exact kernel rel 4.09e-7 PASS.
  Clean filter total on same object 379.64 us (approx 291.15, sel 24.72, tail 92.69), old base+topk 607.14.
  Committed c5325734 (proofs/draft-head-exactbias-v2).
- kfd16 (obj_exact2, old exact_bias v1 + 3-card chain): PASS. tokens MATCH (1035,348,479,685,98) all
  ranks; chain trial normal 0/0/0 forced 5/5/5 PASS; 17-kernel grouped 463.56 us (kRows=512 probe);
  exact_bias 5-launch 212.48 us; chain_row 5-launch 237.00 us; chain3 b16/32/48/64 = 220.4/211.4/211.6/219.0.
- Lead cldraft JOB 1: Tp3Head<Device> in core/offload/ds41_dspark_head.hpp, 18-kernel real pipeline:
  norm, quant, approx, topk(L,pad=1), cand_build, exact_cand, cand_topk, 5x(exact_bias, chain row),
  confidence. Adds kernels vj_ds41_dspark_confidence_m5 (12V/32S/16B LDS) and vj_ds41_dspark_crow_m5
  (13V/18S/0 LDS; header L1 bound once at load). Chain BAR0 mailboxes moved to payload+8 MiB and flags
  +12288..13247 (3 senders x 5 row slots x 64B) so body AR (payload <0.7 MB, flags 0..12287) cannot
  collide across rank skew; timeout flag writes flags[2] in bounds.
- CPU: strict gate 13 kernels PASS; compiler gates confidence/crow/chain VERIFIED_1TO1.
  Audit mock (copy of cldraft/work/audit with all 11 head kernels + true extents from .hip):
  AUDIT PASS 651 pointer checks, bad=0; head-owned VRAM 158,355,456 B/rank (embed 66,191,360 +
  bias table 66,191,360 + local head rows 22,065,152 + scratch ~3.9 MB). output.weight shared (0 extra;
  private copy would be 455,065,600 B total). Committed af8f5bde with proofs/draft-head-api.
- Real S test work/head_real/head_real built: streams S output.weight row slices into VRAM, loads draft
  pack+bias tables+obj_head1, runs 96 anchors each code1/prose1, compares ids to dspark_ref hit.bin and
  confidence to torch sigmoid (refs in work/head_ref). Queued 3-card dshead-headreal2 via tmux (queue long).
- TODO after card PASS: write PASS into proofs/status + INBOX lead; rerun kfd probe with new head object
  (exact_bias group timing, chain with relocated mailboxes); base_approx 289 us next big kernel target.

## Round 13 (2026-12-24 22:34-23:05): committed Tp3Head accounting; r2 refuted; head_real harness fixed
- Committed 2c5f5af8 (Tp3Head::expected_bytes per rank + load accounting assert; 158,355,456 B/rank; Proof: none new draft path). merge_gate PASS.
- Wrote fresh SKILLS.txt with new $MNT/coding/... skill paths + hashes; verified 11/11.
- filter17 (card2, obj_r2run): ran old path + r2 geometry:
  old approx_m5 284.61 us (min283.14), filter total 371.26, sel24.38, cand~15.8, exact_cand40.18,
  ctopk~12.5, exact_bias row0 17.03, chain pass-only b60 82.61, union 226.85, norm12.62, quant11.85,
  topk44.98; all old parity/bound/top256/exact_bias/chain checks PASS.
  r2 (2 rows/lane, 16 lanes/row, 2 b128 x LDS/token): 328.12 us SLOWER vs 284.61 same process.
  Correctness failed (max_abs_diff 3.45e4, bound 701 FAIL, top256 FAIL): epilogue row wave used
  mbcnt lane>>6 (always 0) so only rows 0..7 written. Fixed with threadIdx.x>>6 + 32-bit offset
  addressing; corrected object passed strict gate 63 VGPR/34 SGPR/12800 LDS/0 spills, compiler
  VERIFIED_1TO1 (mul_lo_u32=4 address math). Cancelled queued filter18 after deciding design is
  structurally slower; reverted r2 from ops/kernels, kernargs, gates and probe.
  Corrected model (proofs/draft-head-approx-r2): r2 requested 768 B weight/row-block vs old 640 B
  (+20%) -> 284.61*1.2=341.5 predicted vs 328.1 measured (-4%); halved LDS traffic did NOT help.
  So base_approx is limited by global load-issue/L1 requested bytes (640B requested vs 176B unique
  block, 3.6x duplication: hv16x8, q32x8, h32x8), not LDS 169us floor/HBM unique/ALU. Also compiler
  drains vmcnt(0) before s_barrier so load reordering across barrier does not hide latency.
  Next lever: head-only repacked layout to cut requested bytes/row (or lane cooperation for h bits),
  or head step overhead (18 launches/rank, chain 5-launch ~237us, exact_cand 40us).
- headreal2 (3-card) failed at first upload output.weight rank0: head_real did not load
  vj_kfd_base.hsaco (upload_to_vram needs kfd_memcpy_u32); confirmed by lead cldraft 22:53 (the
  engine does load it). Fixed work/head_real/head_real.cpp: loads base hsaco, uses obj_r2run module
  dir, rebuilt; headreal3 queue attempt refused by card.sh because clmega/clint combined run waits.
  Lead cldraft: do NOT queue headreal again; joined run draft1 uses committed head (af8f5bde).
- Audit mock 651 pointer checks PASS earlier; commit 2c5f5af8 expected_bytes 158,355,456 B/rank.
- Committed proof record 92d70cd7 (refuted r2 + corrected model); merge_gate PASS; tree clean.

## Round 13 continued (23:00-23:20): packed layout refuted; instruction-issue model
- filter19 (card2, obj_pkrun): packed Q5_K kernel (clmega dense_inplace layout), final design
  8 lanes/row pairing two 16-weight slices (lo16+hi16+hdr16 per lane; 384B requested/row vs raw
  640B, 3 global b128 vs 5), 48 VGPR/34 SGPR/12800 LDS/0 spill/3336B text, 5 waves/SIMD,
  compiler gate VERIFIED_1TO1 (waves 5, mul_lo 3 addr math).
  Correctness ALL PASS: max_abs_diff_vs_old 8.712 (reassociation), bound max_err_over_eps
  0.1790 PASS, exact_cand_rel 3.15e-7 PASS, top256_ids PASS max_rel 6.72e-7, coverage PASS,
  counts 273/268/273/277/272 identical.
  Speed: packed 332.31 us (min331.74) vs raw same-process 290.51 us (min289.96) -> +14.4% SLOWER.
  filter_packed total 426.71 vs raw filter total376.88. Old timing unchanged: quant11.89,
  sel24.65, tail92.68, old base+topk616.29, exact_bias row0 16.95, chain pass-only b60 82.72,
  union226.77. Probe PASS overall because packed exact; but speed refuted.
- Corrected model #2 (recorded proofs/draft-head-approx-packed): base_approx is INSTRUCTION
  ISSUE bound. Static block-loop counts from ISA: raw 236 instr/wave-block (80 sdot +24 waitcnt
  +20 ds_read_b128 +7 global +105 decode/fma/ALU/addr); total wave-blocks 1347*4*20=107,760;
  issue floor 236*107760/103.5G=245.7 us; measured 284-291 = 85-86%. Packed loop 280 instr
  (+18.6%: every packed lane spans two 32-weight subgroups -> 10 extra fma +10 mul +5 cvt,
  plus header perm/copies); floor291.5us; measured332.3=88%; ratio predicted1.186 vs measured1.144.
  Load bytes (-40%), LDS (-? same), occupancy (5 waves) did not help because issue slots dominate.
  r2 refutation also explained: extra chains/instructions outweighed LDS halving.
- Reverted packed kernel from hip/kernargs/gates/probe; raw base_approx remains. Committed proof
  record 64d138f1 (merge_gate PASS). Two refuted structural variants (r2 raw W16 R2; packed
  8-lane) + corrected issue model. Next lever per model: <236 loop instr per block-row (cut sdot
  count arithmetic or cut ~105 decode/address + 24 wait instr); old raw layout (one subgroup/lane)
  is leaner than packed (two subgroups/lane).
- cldraft draft1 failed only because gpuq requires --desc (card.sh -d); lead cldraft will requeue
  (not our head). Lead cldraft 22:53: do not queue headreal; their joined run uses our committed
  head (af8f5bde).
- Extra CPU experiment (not committed, reverted): token-loop variant of raw base_approx
  (`base_approx_tl_m5`) still 61 VGPR (no occupancy gain, text 2468B vs2996 but loop overhead);
  forcing launch_bounds 5 spilled 56B (13 VGPR spills) at 48 VGPR -> rejected. Therefore raw
  base_approx stays 61 VGPR/4 waves; any future win must cut the 236-instr loop count itself
  (e.g. arithmetic reducing sdot4 count) rather than occupancy.

## Round 17 (2026-12-24 23:15-...): packed Q5_K layout compatibility + exact_bias split8
- main merged (26c75802 already ancestor); SKILLS.txt rewritten 23:16 for round.
- Critical integration: clmega/attn in-place dense Q5_K layout (vj_ds41_iq1m_dense_inplace.hpp)
  moves output.weight to [0..127] qs, [128..159] qh, [160..171] hdr24, [172..175] halves;
  engine runtime streams output.weight packed. Added packed variants preserving raw arithmetic
  geometry/order and raw kernels untouched:
  base_approx_packed_m5 (8 lanes/row, 5 global loads, one subgroup/lane, packed hdr24 decode;
  58V/35S/12800 LDS/0 spill/3064B text; loop 248 vs raw236 instr),
  exact_cand_packed_m5 (37V/29S/1024 LDS/1380B, 6 waves),
  exact_bias_packed_m5 (49V/30S/40 LDS/1876B),
  crow_packed_m5 (22V/18S/0 LDS/716B).
  Tp3Head target gets packed_q5 flag (default0 raw; 1 selects packed kernel symbols). Header
  mapping checked on CPU for 10000 random blocks x8 groups (hdr24 decode == raw sc/mn), audit
  mock PASS 651. All strict+compiler gates PASS. Committed aec5968f (proofs/draft-head-packed-layout).
  Notified cldraft/dspark/main INBOX to set packed_q5=1 when merging clmega packed engine.
- exact_bias split8 candidate: one candidate per 256-thread block (8 warps/candidate, 256 blocks,
  per-warp ceil(nblk/8)=3 blocks vs v2 5, 1024 vs512 active waves). Raw+packed kernels:
  exact_bias8 51V/30S/36 LDS/1676B, packed 47V/30S/36 LDS/1756B, 0 spill, 5 waves/SIMD, mul_lo=1
  address math; strict+compiler gates VERIFIED_1TO1. Probe adds parity/timing raw+packed.
  Committed 6944d0ca (proofs/draft-head-exactbias-v8). Forecast single launch 17.03 -> 12 us
  (-25 us/draft over 5 launches); not yet wired or measured.
- Cards: gpuq entered "short pause for a queue update" at 23:22 (UPDATE90, up to90min); new runs
  held on client side and join automatically. Queued/held (no -c, distinct -d):
  dshead-filter20b (packed layout parity + timing, obj_pk2run 17-kernel) and dshead-filter21
  (split8 parity/timing + packed parity, obj_eb8run 19-kernel). Two held runs = lane limit;
  do not cancel or resubmit them.
- filter21 (card1, 23:34, obj_eb8run INCLUDING split8 + packed) PASS:
  packed layout: crow_packed diff0, exact_bias_packed diff0, exact_bias8 raw/packed parity diff0.00293,
  filter_packed exact3.15e-7 top256 PASS coverage PASS counts identical;
  approx_packed 294.25us vs raw284.14 (bound0.179 PASS; diff8.709); exact_bias v2 raw16.92us,
  exact_bias8 raw17.42us (+0.50us slower -> REFUTED and removed from source/gates/probe),
  exact_bias8 packed16.45us; chain pass82.94/fallback800.48.
  -> commit 18792a1f: recorded packed card PASS and removed split8 (proof retained refuted).
- exact_cand double-buffer experiment (uncommitted, dropped before card): direct-store vs
  prefetch versions gave 55/50 VGPR (occupancy 5->4 / 6->4 waves) vs baseline43/37; abandon
  without card run, source restored to aec5968f (db proof slug collision restored old files).
- filter20b (redundant packed parity on card0) canceled own waiter after filter21 covered it.
- Packed header optimization: variable shift sc_shift=(g&1)*6 instead of 2 cndmask + per-block
  head_perm_sel recompute; final packed base_approx 58V/34S/12800 LDS/0 spill/3116B, loop
  235 instr (<raw236) vs prior 248. Commit candidate; card probe dshead-filter22 queued (card1,
  blocked ~21) with proof proofs/draft-head-packed-header (forecast 294.25->284us).
- filter22 (card1, obj_pkh, 23:59) PASS: packed approx with variable-shift header decode
  287.38us (min287.17) vs raw approx_m5 284.05 (min283.91) same process = +1.17% (+3.3us),
  -6.87us vs prior packed294.25 (forecast284 off +1.2%). Parity all PASS: crow0, exact_bias0,
  filter_packed exact3.15e-7/top256 PASS/coverage PASS/counts identical, bound0.179 PASS.
  Commit dfca2a43 records result (code 083b2de1); raw path unchanged.
- Round 17 final state: packed Q5_K head compatibility + 287.38us packed approx, exact_bias
  split8 refuted/removed; 17-kernel object strict+compiler gates PASS; raw approx issue-bound
  at 284-290us (236 instr, ~86% of issue floor). Card jobs all done/canceled; STATUS CONTINUE.
