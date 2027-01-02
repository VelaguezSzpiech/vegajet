# cldraft: joined speculative decode (DSpark draft + flow verify)
State 2026-12-24 23:25, lane closed by the coordinator. The draft model has NOT run in the loop yet; there is no tokens-per-second number with it. Labels: MEASURED / DERIVED / ESTIMATE.

## Pieces
- src/tools/iq_spec_decode.hpp + `iq_prefill_decode --spec SHARD1 PLACEMENT MODULES PROMPTS N`. Env: VJ_SPEC_PROMPTS, VJ_SPEC_ENGRAM, VJ_SPEC_HASH,
  VJ_SPEC_DRAFT = (empty: scripted, not a draft model) | dspark | repeat, VJ_SPEC_ARMS (depths, 0 = chosen per step),
  VJ_SPEC_PACK, VJ_SPEC_BIAS, VJ_SPEC_BODY_MODS, VJ_SPEC_HEAD_MODS, VJ_SPEC_DRAFT_BYTES (arena room for the draft), VJ_IQ_CARD_LIMIT_GIB=31.5.
- core/offload/ds41_dspark_drafter.hpp joins Tp3Body (dspark 566c0d79) and Tp3Head (dshead af8f5bde), both merged. One epoch counter.
- work/spec3.sh NAME N ENV.. runs it (PROMPTS, BIN, PLACE, MOD, T); work/iq3 = wrapper, iq3.bin = build with the real drafter.
  Link: objects of main/work/step/ov_26c75802/obj without iq_prefill_decode + spec3.o + manifest.o (core/vjpack_manifest.cpp).
  Build: compile tools/iq_prefill_decode.cpp to work/spec5.o, then work/build3.sh. work/draft1.sh = real draft run.
- work/audit/core2: mock device with body, ring and head kernels. MEASURED 115,329 pointer checks, 0 bad; swapped rank pointers are caught.
  Mandatory after each change of a multi-card host program (g++ -I core2 -I ../../src core2/joined.cpp ../manifest.o).
- Memory: draft 2,454,544,676 bytes on ranks 0/1 (DERIVED from the audit). S315_draft240GiB.place + 31.5 GiB leaves 2,624,624,384. S315_draft.place is too small.

## Findings
- MEASURED (spec1, S302.place, code1, 95 tokens): plain 59.0 tok/s, 64.3 without Engram reads; step ms in the loop, rows 1..6: 16.6 27.2 33.0 40.8 45.5 48.3
  (rows 2..6 from few steps each, scripted drafter, Engram reads serial per row). Undo ran without error, sequence positions always right.
- MEASURED: plain greedy does not repeat: 57 of 96 tokens equal in a second pass. Both passes and the scripted loop drift; reference capture
  code1.cap agrees with the first pass at token 54 and with the second at 57. So equality against ONE plain pass proves nothing yet.
- FROM THE CODE (rep1 tests it on the cards): M6RoutePacker puts cached off-card experts into the first sum group, so rounding depends on
  the slot cache; mode PureM6 orders experts by how many rows share them. 8-bit window rows amplify 1e-7 to about 1e-2 (VJ_IQ_EXACT hides it).
  Repair, off by default: VJ_IQ_EXPERT_ORDER=1 (commit 9e614483): one group sorted by expert id; with a true miss the whole group waits.
  MEASURED on the CPU, tests/test_iq_expert_order_cpu.cpp: 12,000 comparisons, switch off 11,499 differ, on 0. Cost on the cards: not measured yet.
- One row uses other kernels than 2..6 rows, so equality across widths needs one kernel family as well:
  VJ_FLOW_DENSE_M1=0 VJ_FLOW_GU_ROW1=0 VJ_FLOW_CSA_M1=0 VJ_FLOW_CSA_T3=0 ("strict"). In the loop only the rare one-row steps get slower.
- Device::load_hsaco silently replaces kernels of the same name; the draft body skips vj_kfd_base when the engine has loaded it.
- dsmoe 5b21993a merged: Engram rows of a step are issued ahead, six cold rows 5.96 ms, one row 0.08 ms when issued early (MEASURED by dsmoe).
- MEASURED on the CPU (conf.py, pol.py; 384 anchors): tokens per step at depth 5: code1 4.59, prose1 2.93, code1 thinking 3.07, prose1 thinking 2.31.
  The confidence head reads the row BEFORE the last norm; it is calibrated as it is (slot 1: 0.74 said, 0.76 hit). A correction does not help.
  A first fit on the normed row looked 0.1 too low; that was my input error, not the model.
- ESTIMATE from sweep step costs: chosen depth 120 / 80 / 89 / 75 tok/s against best fixed 112 / 79 / 83 / 69 and plain 66.

- The kernel gate table is compiled in. build3.sh links work/hsaco_gate.o, made from the merged list (work/gen/gate.cmake); 14 draft modules pass on the CPU.
- Failed before any draft kernel ran: dspark j1-card-both1 (old gate table), dshead headreal2 (copy kernel module not loaded). So neither Tp3Body nor
  Tp3Head has a card result as a class. Their earlier probes passed (lane notes).
- work/mods/body and work/mods/head are frozen copies of the audited modules; host code = this branch (body 566c0d79 + base-module fix, head af8f5bde).
  dspark d353ed42 (commit without wait) is NOT merged; after merging it run the audit again.
- card.sh overwrites the log on every resubmission and a resubmitted job goes to the back of the queue.

## Runs still needed, in order of value (none is queued). Start in cldraft/work; each script waits for 41 GiB of free RAM, then queues itself.
"Strict" = one kernel family for 1..6 rows: S="VJ_FLOW_DENSE_M1=0 VJ_FLOW_GU_ROW1=0 VJ_FLOW_CSA_M1=0 VJ_FLOW_CSA_T3=0"
### 1. Repeatability (about 2.5 min with loading)
VJ_DESC="Checks that one decoding step gives the same bits whatever is cached and however many rows run, before and after fixing the order of the expert sum." T=290 ./draft1.sh rep1 VJ_SPEC_DRAFT=repeat VJ_SPEC_PROMPTS=code1 VJ_SPEC_REPEAT=code1full $S
Read: grep REPEAT cards/rep1.log. Set 0 = as it is, set 1 = VJ_IQ_EXPERT_ORDER.
- set 0 one-row-again differs and set 1 is 144/144 bit-identical: cause proven, repair works.
- set 1 one-row-again still differs: another source; "window rows ... first: pos P layer L" names the first layer to look at.
- set 1 six-rows against one-row identical: loop and plain greedy can be compared token by token. If only this one differs, a kernel depends on the row count.
- one-row-after-undo against one-row must be identical in set 1, else the undo leaves something behind.
### 2. Real draft in the loop (code1, prose1; depth 5, 2 and chosen; about 3 min)
VJ_DESC="First joined speculative decode with the real draft model on code and prose, compared token by token with plain greedy decoding." T=290 ./draft1.sh draft1 VJ_SPEC_DRAFT=dspark VJ_SPEC_PROMPTS=code1,prose1 VJ_IQ_EXPERT_ORDER=1 $S
Read: grep SPEC cards/draft1.log. SPEC-EQUAL must be PASS for every arm (only meaningful if run 1 is clean). tok/step at depth 5 should be near 4.6 (code1) and
2.9 (prose1); near 1 means body or head is wrong, then run the lanes' own card tests. "draft cost" lines give enqueue, wait and commit.
The "plain" line is slower here than the real one-row step because of the strict kernels: do not use it as the speed baseline.
### 3. The same with the fast one-row kernels, for the speed claim
As run 2, name draft2, without $S. Speed-up = dspark tok/s over the plain tok/s of this run. SPEC-EQUAL may fail here by rounding.
### 4. Cost of the fixed expert order: whole-step sweep, rows 1 and 6, position 16 and 1200, 41 repetitions, with and without VJ_IQ_EXPERT_ORDER=1
(iq3 accepts --verify-sweep like main/work/step/run.sh; the switch is VJ_IQ_EXPERT_ORDER). The sweep has no cache misses, so it shows only the sorting;
the wait on a miss shows in run 3 with and without the switch.
## Later
Start gate/up of resident experts early on a miss; merge dspark d353ed42.
