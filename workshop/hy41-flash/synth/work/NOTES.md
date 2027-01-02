# HANDOVER synth, 12-25 14:13 (coordinator takes over merges and final checks)
1. JUDGE own, after real29own2 (submitted by the coordinator; log cards/real29own2.log, dumps/real29own) has ended with rc=0: `/srv/dev/projects/hy41-flash/synth/work/slide/judge_own.sh` -> last line VERDICT PASS or FAIL (all six texts, rule in src/proofs/synth-gu64/RULE.md). "NOT YET" = run missing or incomplete. Five texts passed (slide/verdict5.log).
2. SWITCH ON after PASS: `git -C /srv/dev/projects/hy41-flash/synth/src merge --ff-only hy41/synth-gu64` (3f951e29: adds only tools/hy41_base.sh, the code itself is already on hy41/synth 393e8ffc). Then change the top line of COMMON.md and tell the lanes. After FAIL: `git branch -D hy41/synth-gu64`, nothing else to undo, gu64 is off without the arm word.
- NEW BASE ARM: ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64@card@lines@site@ahead@two
- OLD BASE ARM: the same without +gu64, list pack-lin.txt.
- Engine: /srv/dev-bulk/builds/hy41/synth/real26/hy41_engine4 (build8.sh); modules real26/mod; code list real26/pack-gu64.txt; table copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin. Whole run line: slide/run29.sh NAME gu64.
- All arms of one load need +gu64, the engine refuses a mix. Old and new base can only be compared between loads.
- MEASURED speed (real26a-d, 4 loads): new tokens 7537.6 / 7546.9 against 7837.5 / 7825.4 us; 1199 given 7875.2 / 7898.9 against 8135.7 / 8148.9.
- CPU checks: arm lists 2,047,500 launches, 243 damaged ones refused; loader 288 experts byte-equal (gu64-cpu.log, gu64-weights-all.log); replay of the newest source with gu64: PASS, engine check 1575 launches, addresses inside the buffers, --stamp and --twice show every repeat (slide/rg.log).
- OPEN: `card.sh -p synth-gu64` is refused, its proof names simulator b7528db12e72. The repeat with 3d90b9a1ce3b ran out of 25 minutes (rc=124, only format 22 done, equal bits; slide/gu64-sim.log). Kernels are the same machine code as balance's modules (.text of all six compared).
- PORTING to the new base: draft2 k-row gate/up (vj_hy41_gu_rows_*, core/hy41_rows_step.hpp: reads the OLD weight order and replaces the old launches) MUST be ported. split: gux64 excludes gu64, down64 must be allowed beside gu64. ffn (dsexp kernels, hy41_ffn.hpp) and plain (vj_hy41_gu_pull, gu_ready) stand on the old order. NOT touched: plain2 (@l2test), decode3 engram2, attn split_lin, draft. From reading the diffs, not from a build.
3. @ram (plain 91e7b314) IS MERGED, off by default, PARKED: never run on a card. Resume: `slide/run28.sh NAME plain-row-ram,OTHER_PROOF ",@ram,,@ram"` (proofs need 200 us together, it claims 60; the script checks 32.3 GiB and holds both heavy.sh slots). run28.sh still has the OLD arm and list: put in +gu64 and pack-gu64.txt after the switch.
4. DUMPS in /srv/dev-bulk/builds/hy41/synth/dumps. STAY until the verdict: real29nudge (0.8 GB), real26b (0.85), real29own. CAN GO now: real26a and real27slide (same files, 1.7 GB; logits equal to the base in real29nudge). After PASS keep real26b as reference of the new base; real29nudge and real29own can go. Deleted: real26c, real26d.
5. VJ_VA_SLIDE: bit-equal (real27slide, slide/cmp.log); count with `python3 -I slide/count.py`. --stamp with @ahead fixed (b7937e52), refused where it has no effect (85163e4b).

# synth: NOTES (successor: start here)

Goal: speed of the whole 42-layer step on the three cards with synthetic weights, trace for lane rule, fast against plain step. Synthetic weights
measure TIME only; they say nothing about correct model output.

## Files (branch hy41/synth)
- core/hy41_synth.hpp: generator. Each value = hash(seed, tensor name, row, column) in FILE coordinates, so whole tensors are equal on all cards and
  CPU and card make the same bytes. IQ blocks: all bits random (every pattern is a valid block), block scale a normal fp16 in [base, 1.25 base].
  Q8 int8 -127..127. Norms 1 +- 0.1, products near rms 1, router logits rms 1 with bias +- 0.02. Inputs: synth_inputs, tokens: synth_token.
- ops/kernels/vj_hy41_synth.hip: fill kernel. tests/test_hy41_synth.cpp: its address proof for all 4134 shares.
- tests/test_hy41_synth_flow.cpp: the step of three cards on the CPU emulator with ALL layers behind guard pages; weights are made at the first
  touch (SIGSEGV handler) and thrown away again: under 480 MiB (light.sh), about 5 min a position. --dump for tools/hy41_compare.py.
- tools/hy41_synth.cpp: the card program. Arms (plain, again, fast, ...) share the weights; every step is compared with the first arm (logits, token),
  --trace-at compares every site and names the first layer that differs; --stamps prints MRI lines (rule/src/tools/hy41_mri.py) and KIND totals.
  --from P: position P with caches of zeros. --share K: one card alone without exchanges.
- tools/hy41_rows_bench.cpp: host path of the Engram rows, no card needed.
- Build: OUT=/srv/dev-bulk/builds/hy41/synth tools/hy41_build.sh kernels engine synth synth-cpu (KERNELS="vj_kfd_base vj_hy41_step vj_hy41_synth"),
  through light.sh. cmake/generated/hsaco_gates.inc is a copy of core's.
- core/hy41_arms.hpp: arms with fused kernels as switches joined with '+': ffn, dense. fused_arm() turns the plain list into the arm's list; the card tool
  and the CPU proof both use it. A new kernel = a new switch there (+ module in tools/hy41_ffn_build.sh, + line in tests/hy41_ffn_emu_run.hpp).
  Joined and packed weights: SynthJoinKA in core/hy41_synth.hpp (sh_gu, up_down, q_b3, expert units), checked against the host packers in
  tests/test_hy41_synth_join.cpp. Plain and packed experts do not fit together for 42 layers: --save FILE (plain), later --against FILE (arm).
- Proof of an arm: test_hy41_synth_flow --arm X --pair 1 (each fused launch and the plain ones it replaces from the SAME input, limit 1e-6), then
  --arm X (whole step, addresses). Without --pair the whole step differs by 3e-5 at layer 0 and grows to about 1e-4: the cache is FP16, a last bit in
  the input flips stored values. The cards show the same 3.138e-5 at the same place against the CPU, but over 66 steps the arms reach relL2 0.9 and other tokens: amplified rounding: step4 shows 0 of 2439 fused parts over 1e-6 from equal input on the cards, and plain with one last bit changed (arm nudge) drifts as far.
- gatecheck (tools/hy41_gatecheck.cpp): the runtime's own check of .hsaco files without a card. Run it on every module folder before a job.
- Between two processes on the cards wait until mem_info_vram_used is small (run.sh of card2): the driver frees late, step1 lost its third run.

## Facts
- MEASURED: 64 Engram rows + 1 embedding row by direct reads on the SK hynix drive: 822 us median (16 threads), 1038 (8), 882 (64).
- MEASURED 12-24 23:10 (step1): plain step 42 layers 30353 us = 32.9 tok/s, again 30306, fast schedule 31220 (bit-equal). GAPS-step1.md, cards/step1.trace.
- 69.15 GiB of synthetic weights are made in 0.6 s.
- Experts: 105 different per layer over 8 stamped steps, 115 if drawn evenly; 1.06 of 16 repeated from the stamped step before, 0.50 if even.
- NOT integrated: attn's window kernel hung a card and was refused for spills (w3); balance's gather fails the gate; flow-wip is unproven.

## Astra round 1, 00:39
- Preserved both inherited edits efd40114. Step5 source 0f6af9b5 (+ proof note 16bde0d9), immutable $O/card5 where O=/srv/dev-bulk/builds/hy41/synth. Link uses same object + new registry from combo6; attn_out = exact flow module compiled contract off. Switch forward_local changes both projection producers to vj_hy41_out but sites still send; forward sends early. 83 pairs/rank. --long-steps N creates fresh arms and caches at position 1000 in the same process, --steps 66 first. CPU smoke5, bounds5 (3 ranks x 132 positions, baseline unchanged except validated producer and sent flag), modules5 logs plus flow/work/forward-cpu.log. forward5.log full guard tests at 0 and 1000 started 00:31. No timing credit until paired card result.
- Next source 64e6da85: +units (additional 2003828736 bytes/card for A/B; layer 15 raw); IQ3_XXS gu18/down18 separate symbols, 03967acb tiny input fix and pinned raw dsexp. units6/build.log join byte match and object checks. units6/check --arm ffn+dense+units --pair 1 --pos 0 --cache 60 through light.sh -> work/units6.log. bounds6.log PASS. tools/hy41_ffn_build.sh emu trailing empty entry fixed after all objects built.
- a5e76a29: +screen after dense (never --pair); full original h1 replay outside timing, check each retained bit, tie and local token. W8/pick SHA identical to math probe; screen6.log rank checks PASS. combo6/hy41_synth and mod built, runtime gate passed. Add SHA256SUMS after finalizing modules. Corrected compact attn 671b135e: compact/mod/window,sparse hsaco after 0644d029; compact6.log build plus --pair at 1000. Only use after CPU passes; prior 880320bb failed real window. NO +gate, NO balance, NO direct FFN yet.

## 00:46 handoff (supersedes earlier card paths)
- Step5 ran $O/final5/run.sh, NOT card5, after +screen passed. $O=/srv/dev-bulk/builds/hy41/synth. This is the combo6 host a5e76a29, gate registry current, with step4 weights generator + step4 expert modules unchanged between arms (synthetic only), flow attn_out -ffp-contract=off, math W8 screen and pick identical SHA to math. CPU proof final5bounds.log all 132 positions, smoke5.log, forward5.log, flow/work/forward-cpu.log, math/work/head-step-cpu.log. Both flags ON always. MEASURED +screen wins bitwise in both ranges. +forward exact but loses, leave it off. Analyze: python3 -B tools/hy41_synth_summary.py ../work/cards/step5.log.
- Step6 $O/final6: same modules as final5 + compact window and sparse (SHA identical to attn compact real CPU PASS log, worst 6.22e-7/7.58e-7). Host 96585951 checks both barrier status words. combined6.log entire list bounds incl window and sparse 3 ranks 132 positions, counter increments; test macro CHECK_ATTN with CHECK_SCREEN CHECK_UNITS. Extra long CPU emulator compact6.log built, waiting light.sh cancelled (slots needed by other lanes). Queue via card.sh -p hy41-compact-attn,math-screen-step. Raw TARGETS classifier currently puts query_norm+q_b+k_b+attend+values in rest; summary script groups in attention.
- Step7 will use $O/combo6 modules (all 20 gate PASS; *not* final5/6 weights generator) and latest host with --trace-at diagnostics comparing the 10 changed launches vs raw dsexp with same input. units6.log guarded 42 layers position 0 --pair 1 PASS, 4.9e-7 worst, all IDs exact; bounds6.log and combined6.log all 132 positions; kexp/work/real7.log 1.46e-7 down, 2.37e-7 GU. Never use synth unit layout without matching generator. Use separate frozen directories and update mod/SHA256SUMS + sums before submission.

## 00:56 handoff
- Step6 compact rc3 and step7 units rc3 explained through card.sh. Not exact full logits. Do not retry unmodified. attn/work/diag.log shows window local CPU partial error at pos1000 9.564e-7, no cache bit flips over first 3 layers, NOT a GPU proof. Step7 $O/final7, 74d53be7 (--trace-at untimed raw comparisons). All 180 raw equal-input comparisons PASS, but synthetic stream changes after FP16 cache and final tokens differ. Keep plain expert storage for small formats. forward5.log extra full guarded pos1000 PASS.
- Step8 28148192: $O/combo8/link.sh regenerated gates and linked, immutable $O/final8/run.sh. +site4 and +early alter HC layout and router group order only. +slice leaves Q/K and cache untouched, +heads replaces Q/K/V. All four module SHA match producer CPU and strict builds (ffn/site8/site4, ffn/early10/early, attn/vj_hy41_slice, attn/vj_hy41_q8_heads). 53 unique kernels in 24 objects preflighted. --trace-at checks original attend on same input into shadow, same for K/V and Q bits, outside timing. CPU test_hy41_synth_switches.cpp -DCHECK_SLICE -DCHECK_SCREEN -DCHECK_ATTN -DCHECK_UNITS checks 132 positions * 3 ranks 42 layers. Tests combined8b.log, guard8.log (+slice +site4 at 1000), heads8.log (+heads at 65), early8b.log (unchanged descriptor and scratch addresses, old hook), router-grid8.log exhaustive, early8c.log final hook. Never use early8 first build: 0c50bd1b ONLY for choice/ffn_in and adapter, use 3f659226 for q8 ABI and row1 or it silently does not reorder.

## 01:13 after reboot — replaces all previous GPU commands
- CRASH rule: read COMMON.md, no old binary. c7b3a121 (guard in 126b704b): prepare_compute, load modules, allocate all rank arenas and peer inboxes, validate every dispatch (including staging, traces and h1 replay) BEFORE activate_compute_ranks, repeat validation on actual submission. Only TP3 ffn+dense [+screen +site4 +early +q480 +engram], context <=2048; other unvalidated arms fail closed. --dry 1 uses simulated addresses without opening KFD. Test test_hy41_synth_guard.cpp 19 negative cases. Full command CPU log preflight9.log 1069014 dispatches pass. Use $O/engram9 (25 modules, same as final8 plus vj_hy41_engram, gatecheck passed); first run one single step guard9 via -m exact. No speed claim.
- Step8 before reset: actual strongest bit-exact combination ffn+dense+screen+site4+early, NOT +heads +slice. Use this as b, step9 arms b,b+q480,b+engram,b+q480+engram. Q only from heads, all original K/V, raw small experts. 15e9fd1f parallel Engram reduction derived -60us; 7dd00ac3 Q grid -200us vs control. Strict 33 VGPR/24 SGPR/884 LDS/0 spills/4136 bytes, CPU guarded 16 real Engram coefficients cases bit-identical and 7.49e-8 vs double, engram9.log. No card gain yet.

- guard9 passed 6760 actual checks and one step. step9 launched through card.sh -p synth-engram,synth-q480, program in $O/engram9. Future $O/combo10 staged quartet.hsaco SHA e72074b0... matches ffn, grid paths reuse modules. Use combo10/link.sh only after adding vj_hy41_site_quartet tiled registry entry (waiting for step9 to finish). CPU guard10.log and grids10.log PASS. Guard9 does NOT qualify a new binary: single-step check again before each new program. Attn ordered probes remain on HOLD.

## 01:29 current
- STEP9 exact short + long! See step9-summary.log. Actual tested binary $O/engram9/hy41_synth c7b3a121, highest exact b=ffn+dense+screen+site4+early+q480+engram. Step10 immutable $O/combo10/hy41_synth debf4ca5 checks +grids +quartet (modeled 267us). CPU validated by guard10.log (3 layer TP3) and grids10.log, every position --dry 1078086 checks; quartet SHA identical to ffn, 53 VGPR no spills. guard10 one-step status job first, then if successful after checking queue and flags use -c 0,1,2 -p synth-exp-grids,hy41_ffn_quartet step10 -- $O/combo10/hy41_synth --mod $O/combo10/mod --arms "$b,$b+grids,$b+quartet,$b+grids+quartet" --steps 66 --long-steps 66 --trace-at 0,1,65,1000,1001,1065 --stamps 8 with both VRAM flags.
- CPU-only next bundle 40f66b77 +iq2 preserves raw slots and mixed layer; use KERNELS=vj_hy41_synth new module. IQ3_XXS units remain off. +prefold 6eeebefc requires +site4, never +quartet, all 79 pairs validated by matching original launches before activation. Tests iq2-11.log, guard11.log, iq2bounds11.log, fold11.log. combo11/preview is for --dry only (old registry); add entries for gu16 gu22 prefold8/12/24/site_prefolded and rebuild before any use. Need additional proven non-overlapping change; do not queue these alone. Pending offline-only ordered attention NO clearance; coordinator approval required.

## HUNG CARD — 01:38:51, coordinator action required
- CARDS_DOWN says closed globally during flow/roles2 at 01:38:50. cards/step11.log was WAITING then refused by CARD GUARD, rc1 sec=0, no synth dispatch, explained. No retry, reset, clearance or reboot by this lane. CPU only until coordinator handles it. No waiting jobs of ours.
- guard10 PASS 6760 actual dispatches. step10 MEASURED best exact synthetic b=ffn+dense+screen+site4+early+q480+engram+grids at debf4ca5: 11454/41598 us, 87.3/24.0 tok/s, 33.5/9.2% ceiling. +quartet rejected. For all pre-60d11944 runs, exact means zero full logit relL2 and identical tokens, not a byte comparison of signed zeros. See step10-summary.log. Real comparison is core/work/cards/first8.log not this fixture.
- Step11 ready at 0cd187d6, immutable D=/srv/dev-bulk/builds/hy41/synth/combo11. New gate list and binary, not the preview. CPU q8exact11b.log (1337058 simulated dispatches); q8guard11.log PASS; fold11.log PASS; iq2bounds11.log PASS. guard11 actually ran ONE full 42-layer step before the unrelated block: 6856 allocated checks before queue activation, status clear, Q/K/V 378 bitwise equal, 42 raw controls worst 4.557e-8. No speed number. 60d11944 onward summary reports separate bit comparison.
- AFTER clearance only: verify coordinator and queue, hashes and gatecheck, dry and one-step status again if required. b=ffn+dense+screen+site4+early+engram+grids; both VRAM flags 1. card.sh -c 0,1,2 -d plain-description -p synth-q8exact,synth-iq2,hy41_ffn_prefold step11b -- $D/hy41_synth --mod $D/mod --arms "$b+q480,$b+q480+prefold,$b+q480+iq2,$b+q8exact,$b+iq2+prefold+q8exact" --steps 66 --long-steps 66 --trace-at 0,1,65,1000,1001,1065 --stamps 8. Proof 455us. +q8exact stage A joins sparse index K (targets.py should attribute q_a+kv_a+gate+index_k to attention; tools/hy41_synth_summary.py does). Ordered attention stays disabled, no clearance. New balance screen6 v2 in INBOX, not integrated.

## READY-CARDS — CPU evidence only, step11b pending coordinator review, no new submission
- HUNG CARD closure remains binding. Step11 never started. Frozen combo11 at 0cd187d6, program SHA 736bb848bf4bd1caebff58d2993f9e362a6d02b19c93ca28b254418ae7f38801; module manifest SHA d42d59b6356849ccc39f90d3cc4d7abe2219c720352a814cd6a2f1c8deade9d1. Log synth/work/waits11b.log CPU PASS: 1160676 model launches, 58740 TP3 sites, 5 arms x 132 positions. All site launches use a queue barrier; producer dispatches retire before consumption. Exact per-rank tx/rx/tag correspondence. Actual site grids 8x128 with 32476 LDS, 54/64 VGPR, 120 concurrent group slots per 60-CU card; hc_site 1x1024 with 684 LDS, 46 VGPR, conservative 60. All producers fit without evicting any consumer, even capped at exactly 8/1 slots. Consumer-first rotating rank and reversed peer group order PASS; lost peer and one fewer slot force bounded failure in the simulator. The CPU test models progress, not PTE liveness.
- Kernel audit: vj_hy41_cells.hiph take_cells returns false after >5000000 clock ticks, site.hip writes ex.status=1 and exits on peer or local failure; step.hip hc_site does likewise. Compiled ISA 2/4 s_memrealtime and 1/2 deadline literals verified per module. Ffn_in/early uses last router arrival, not a spin; prefold publishes before a separate barrier; no other cross-group waits on these arms. Host wait_idle has a 10s bound, failure terminates program, ex.status checked every step. timeout11.log step emulator includes missing/sticky peer controls, PASS. No clearance inferred; coordinator must review before run. Reproduce from src using PATH=/opt/rocm-6.4.1/llvm/bin:$PATH ../../light.sh tools/hy41_wait_check.sh $D $b+q480 $b+q480+prefold $b+q480+iq2 $b+q8exact $b+iq2+prefold+q8exact.

## 01:59 after coordinator reopened cards
- Prior HUNG CARD entry superseded. Coordinator authorized step11b at 01:51. Guard11 tested combo11 frozen 0cd187d6; step11b ran that same binary 29 s, five arms. Keep ffn+dense+screen+site4+early+engram+grids+q8exact. 132/132 full logits byte identical. +iq2 and combined drift, +prefold smaller than threshold. See step11b-summary.log. TARGETS misclassifies q_a+kv_a+gate+index_k (243.36/243.18 us) as rest; corrected rest 108.88/108.92 vs 30. Real weights are separate: core first8 10.816 ms with host, 92.5 tok/s, 35.4% ceiling, different arm.
- $O/cpu12: ordered attention CPU only (e86720b0), screen6 (6858442f), local split stack (50df15be). Ordered and stack hard-refuse live runs until coordinator clearance. Simulator work: ordered12.log, real12.log, ordered-isa12.log, stack-isa12.log, stack12.log, screen6-bounds.log, screen12c.log. CPU preflight 1880613 dispatches across seven arms. Legacy split 352/352/1024, NOT the balance lane newer sparse cuts. Do not mix builds. Current q8exact stage A 1190.54 us rank0 short, not 1329.58, so vs 1121.28 probe only ~69us incremental, plus ~30us for screen6 over W8. No standalone submission for those two. Ordered approval needed for the largest time gap. Original step11b program has not been overwritten.

## READY-CARDS — CPU-only step12, request coordinator review before hardware
- CPU integration 9b43db20. No step12 GPU run. Log finalcpu12.log: 40 modules gate, 1629936 model dispatches covering 82236 TP3 sites, all 7 arms, 132 positions. dry12.log PASS 1880613 dispatches incl trace/staging/replay. Existing HC peer/slot proofs unchanged. vj_hy41_stack_push2 on this build SHA b0621066... (local sparse shares 352/352/1024, NOT 320/384/1024). 241 sparse / 361 window x192; 38 VGPR 43 SGPR 1636 LDS, 360 conservative resident slots/card. Only group 0 waits. Every nonzero producer is independent, so even 2 slots suffice; 1 slot and lost-cell negative controls timed out. gather_one.hiph checks clock after bad cell, threshold 5000000, failed flag -> ex.status. ISA s_memrealtime x2 and deadline literal 5000001. stack12.log PASS all full lists incl tag wrap and legacy real Q8 blocks, 1.25e-7 vs double, bit-exact vs row1. No cross-group spin in ordered, head6 or q8exact; scores and value launches separated by barrier, all slices validated against dedicated per-card allocation and replayed byte-for-byte; see ordered12.log and real12.log. 32 guard negative controls PASS screen6-bounds.log.
- For review: b=ffn+dense+site4+early+engram+grids+q8exact. --arms "$b+screen,$b+screen6,$b+screen6+stack,$b+screen6+ordered,$b+screen6+ordered_split,$b+screen6+ordered_pipe,$b+screen6+stack+ordered_pipe" --steps 66 --long-steps 66 --trace-at 0,1,65,1000,1001,1065 --stamps 8. Live ordered and stack are deliberately refused until review. After approval add selected module names to tools/hy41_synth.cpp (vj_hy41_stack_push2, vj_hy41_ordered, vj_hy41_ordered_split and vj_hy41_ordered_pipe) and remove only the corresponding offline refusal. Rebuild, repeat --dry, wait audit, one-step status smoke. Do not mix builds. Card jobs only detached per COMMON point 8.

## 03:00 Opus owner of synth — real engine, replaces the synthetic plan above for speed work
- Branch hy41/synth now contains core 358bd59e (merge 2176f886). tools/hy41_engine.cpp: `--arm A,B,A,B` on one load, `units`/`iq2` with a second packed copy (4.995 GiB per card, arena about 28.7), 5th case field `nudge`, SynthGuard on every new launch list, modules + pinned inputs + inboxes before activate (crash rule 10). core's own engine still has the old order.
- Guard widened on purpose, please review: vj_hy41_q8_attn_in_16 also with 3 segments (window layers; kernel takes 2..4), new rules for q8s, q8 to q8s repack, gu/down unit iq3xxs. No address or span rule relaxed; 145 damaged launches refused (real13-cpu.log).
- BLOCK TABLE (tools/hy41_blocks.py, work/blocks/trace1.txt, from core trace1): step 9607 us; blocks 9781 in step, 7105 where a probe exists, floor 4288. "3 ms lost between probe and step" is REFUTED: kernels with an own probe run at probe speed. DERIVED loss 1.06 ms = sites 664 us (8-group site 9.6 us alone, about 15.7 in the step, transfer and polling) + experts 340 us (small formats not packed in the real engine) + about 57 us rest. Waiting for the slowest card 78 us. Fences, barriers: no gain (flow pair2).
- So the rest above the floor (about 3.5 ms) is the kernels themselves: experts, ffn_in, small attention launches, sites. Launch cost 574 x 1.6 = 0.92 ms.
- first11 against first12: only `+q8s` differs (order of sums). On the 60 short-text positions with a CPU reference: relL2 to reference geomean 8.97e-4 (first11), 9.51e-4 (first12); first12 is closer in 20 of 60. No gross fault, but not proven equal. Long case: needs run real13 (logits).
- tests/test_hy41_slice_guard.cpp does not compile (old API since e86720b0), not used, not fixed.
- RUNNING: O=/srv/dev-bulk/builds/hy41/synth/real13, `run.sh real13guard guard` (one step per arm), then `run.sh real13 full`. Logs work/cards/. Compare: `python3 tools/hy41_logits.py $O/dump-real13/e0/long.hyg $O/dump-real13/e0/nudge.hyg $O/dump-real13/e1/long.hyg $O/dump-real13/e2/long.hyg`. Refuted if units+iq2 saves under 200 us (proofs/synth-real-units).

## 03:15
- q8s and units+iq2 are NOT exact until real14trace is read: `python3 tools/hy41_trace_diff.py D/e0/long.trc D/e1/long.trc D/e0/nudge.trc`, D=/srv/dev-bulk/builds/hy41/synth/real14/dump-real14trace. Arm A there is the first11 arm (q8attn), not the plain list. Files 1.8 GB each: delete after reading.
- Ninth token of the long case: q8s 4585 leads 5438 by 0.0187; largest logit difference between the arms at that step 0.93.
- NEXT: `real15/run.sh real15speed speed` (q8s, @site of ffn, @lean@site, two rounds, one short load), then units+iq2 traced against the same A.

## 03:45
- Merged hy41/attn (766f1ec3): switch `+beside`. CPU: real16-direct.log PASS, 4.6 million launches, 621 to 567 launches per card (13.5 per layer). Build real16, engine af995c91da067239 from a3963a07. Jobs: `run.sh real16guard guard`, then `real16speed speed`, then `real16trace trace` (rule 2 for units+iq2 and beside).
- Branch hy41/synth-ahead (3ea344dd): `@ahead`, a step published in five parts, so that layer 0 starts on the embedding alone and the Engram rows of layers 1, 11, 21, 31 are read by io_uring meanwhile. NEVER ON A CARD, waits for the coordinator's review (rule 84: partial lists on cards that wait for each other).

## 04:00
- hy41/synth now holds ffn's @join (bfaf75cd) and my @next. Build real17, engine fc49633436141e87, `real17/run.sh NAME guard|speed`. CPU: real17-direct.log PASS (4118400 launches, @join list 489 launches = 11.6 per layer), 36 modules ok, ffn's lock-up model site-join-flow.log PASS.
- @next (proof synth-record-ahead): launches of step n+1 are put into the queue while step n runs, headers invalid, write pointer untouched; published after the result of step n. No runtime change: Device::wait_idle already keeps the argument slots of newer launches. Two of three steps, because slots (2048) are free again only after a step without a successor. Never with dumps, stamps or read-backs through the queue.
- ORDER OF JOBS: real16trace (waiting), real17guard, real17speed. Then: trace diff with tools/hy41_trace_diff.py e0/long e1/long e0/nudge and e0/long e2/long e0/nudge, delete the .trc files; hy41_reference.py with the real17speed dumps (e0 = beside, e1 = beside@join).

## 04:15
- hy41/synth c3229729 also holds attn's @card. real17 rebuilt from it: engine 70ed662aada77467 (replaces fc49633436141e87, which never ran). CPU real17-direct.log PASS for @join and @join@card, 36 modules ok. run.sh: guard = X, X@join, X@join@card, X@join@card@next one step, then six; speed = the same four, two rounds, long and short cases once per arm.
- Base trace and control stay in real16/dump-real16trace/e0 (3.6 GB) until real16trace2 is compared. Then delete all .trc.

## 04:25
- real17speed never started: queue closed at 04:05, card 0 hung in a job of the DeepSeek project while ours waited. Card reset by the queue's tool, coordinator cleared the resubmission. RUNNING: real17speed2 (proof synth-join-card), arms X, X@join, X@card, X@join@card, two rounds, case new = 110 generated tokens.
- hy41/synth 966d07e9 = ffn's merged branch: ffn's @next (every plain step, two halves of the slots) replaces mine. @ahead is in the same source and must NOT be used before the coordinator has reviewed it.
- real18 built from it without heavy.sh (its lock is held by the CPU reference of the long case, let it run): every file through light.sh with g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384. Engine 41aa44d7b97d19d0, byte-identical to ffn's merged2. Modules = real17 with ffn's new site and site4. `real18/run.sh NAME guard` (one step, then five), then `speed` (K@lean against K@next; proof synth-record-ahead). If @join or @card is refuted by real17speed2, change K in real18/run.sh first.

## 04:45
- BEST ARM: ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside@card@site with @lean, @next or @ahead (@ahead reviewed by the coordinator, two steps ran in ffn/work/cards/ahead_two.log). @join is refuted and off. Acceptance table of all non-bit-equal arms: TRIALS.md, real16trace2.
- hy41/synth contains ffn's merged3 (7c88f90a) and --profile-at. Build real19, engine 101e808fa47beb5f. real18speed withdrawn on the coordinator's order (contained in ffn's ahead_speed).
- RUNNING: real19trace (`real19/run.sh real19trace trace`), windows 8:28 and 1090:1120. Then: python3 tools/hy41_blocks.py ../work/cards/real19trace.log at=8 OUT.tsv, and at=1090; write GAPS-REAL.md. In the windows steps go the plain way, not in five parts, so the waits of @ahead are not in the table.
- Next merges, coordinator's order: split_q + beside, then split_r.

## 04:50 sites taken apart
- NEW @sitelog: vj_hy41_site4_log (ops/kernels/vj_hy41_site.hip, VJ_HY_SITE_LOG), log layout in core/hy41_ffn_abi.hpp, evaluation tools/hy41_site_log.py DIR. CPU: site-log-cpu.log, 216 cases, all memory equal to site4; same rounding instructions. Build real20, commit 769eeaa9. `real20/run.sh real20guard guard` first (PACK=pack-log.txt), then `real20sites sites`.
- Waiting: real19trace2 = trace of the best arm with the right code list (PACK=pack-best.txt).
- Old lesson that counts for the design: early sends from the product (+forward, step5, synthetic weights) lost 106/148 us in the whole step. Do not repeat without a new reason from the clock table.
- Suspicion to check in the table (ESTIMATE): the cells to the peers are stores, and s_waitcnt vmcnt counts loads and stores together. If they return in order, every load after the send waits until the other card has confirmed. Then "first weights here" is late by one trip over the link.

## 05:50 HAND-OVER
- BEST ARM on the cards: ...+beside@card@send@site2 with @lean (guard) or @ahead. @send@ahead together has NOT run on the cards yet. Build real22, code lists pack-best.txt (@site, base) and pack-send.txt (@site2).
- READY, NOT SUBMITTED: `PACK=pack-best.txt,/srv/dev-bulk/builds/hy41/synth/real22/pack-send.txt real22/run.sh real22speed3 speed`, base against @send, both @ahead, twice, cases long, en, new. card_gate.py refuses it: 152 us claimed, 200 needed. Coordinator decides (limits are his), or bundle another exact gain of 48 us.
- NEXT IDEAS for the link (now the largest part of a site): (1) cells of 64 bytes with one check word: 13 lines instead of 16 per 64 columns, ESTIMATE 40 us; the format is shared with lane split. (2) card 1 behind the x8 slot decides: give it a little less work so that its cells leave about 1 us earlier (lane balance), ESTIMATE up to 80 us. Sending to card 2 first moves the wait to card 0, no gain expected.
- A dry pass over the finishing code to warm it does not pay (DERIVED: the dry pass is as cold and as long as the real one).

## 05:55 Bundle: @send + split_r2 with its choice fetched (build real23)
Merged hy41/split ee2ef97a, then 7e560579. split_r3 is refuted by split, only its switch came along. @sub8 is out of the engine.
SHARED THINGS: cells of split_r lie in boxes of their own behind the site boxes (split_r_box, by parity of the layer), tags come from the same counter (tag_after of the site that ends the MoE half). Status word: the same one. A box is filled again two layers later; both peers must have passed a mixing site in between.
RULE 1 (coordinator's review): partial must not overlap cur, streams, post, sync or the status word of a site that sends from groups of its own. In SynthGuard::dispatch, 8 damaged forms refused.
RULE 2: nothing starts beside such a site. WHAT ENSURES IT: the barrier bit of the NEXT packet in the queue; it waits until ALL groups of the site have ended, senders included. SynthGuard::send_closed checks the bit on the site and on the launch behind it in every new list (engine: check_list); behind the last launch of a list comes the status copy, always with the bit. @ahead: a part is let go by the host, but its first packet is behind the same bits, so a part never overtakes a site. 1422 places with the bit taken away are found.
SLOTS: with @send a site needs 9 groups at once instead of 8 (8 wait for cells, one must send). 120 fit on a card and nothing runs beside it. One slot less ends by the time limit (test).
CODE LISTS: tools/hy41_arm_list.cpp now knows @send, @card, split_r2 and the screened head; pack-best 31, pack-send 31, pack-both 32 kernels, exactly those of the arm. The earlier list of the best arm (30) lacked head_screen8 and head_pick and held q8_row1_nb12, which does not run: base numbers from real23 are not the same program as before.
CLAIM 329 us = 152 MEASURED (@send) + 177 DERIVED (choice 8.48 -> 4.16 us, 41 layers). split_r2 without fetch is not claimed: its base had foreign kernels in the list.
Mistake: the merge of 7e560579 (5883effa) was committed with conflict marks in tests/test_hy41_real_arms.cpp; repaired in the commit after it. Do not build tests from 5883effa.

## 09:50 New tokens cost 306 us more than given ones: what it is and three ways out (CPU work only, queue closed)
MEASURED (real23speed, 109 new tokens): on the cards 8118 against 7812 us. Rows of layer 1 are there 302 us after they are asked for, released 369 us after layer 0; a card has nothing to do for 179 us (median). Layers 11, 21, 31: nobody waits (0 us). So ONLY LAYER 1 counts, and 179 of the 306 us are explained. OPEN: the other 127 us. In case few (positions 1 to 5, real23guard) the idle time (160) explains the whole difference (150). Next engine prints idle time and card time of every new step, to see whether they move together.
NOTHING OF LAYER 1 CAN RUN BEFORE ITS ROWS: the rows change the four streams, and the first mixing site of layer 1 reads all of them. Doing it on the old streams and correcting later would change the bits. Moving weights ahead into the L2 (4 MB) saves about 4 us. So: get the rows earlier.
THE DRIVE (tools/hy41_drive_probe.cpp, work/drive-probe.log, MEASURED, 16 reads after 8 ms of rest, medians of 200 to 300): one read alone 105 to 110 us on BOTH drives; 16 at once 330 to 359 as today (one ring, SK hynix), because the slowest of 16 decides. Kernel thread instead of the call (SQPOLL): submission 63 -> 1 us, total unchanged to -30. Two threads 298 to 303. Samsung alone, two threads 257 to 280.
WAY B, both drives: 8 reads each, one ring 231 to 262, two threads 202 to 220, four 193 to 227. Needs 17.8 GB (half of the table) on the Samsung; it has 108 GB free. FORECAST -115 to -130 us of the 179 for EVERY new token (DERIVED). Risk: a helper thread that loses its CPU: two medians of 1 and 4 ms at load 14 with four threads; so at most one helper, and the main thread submits what the helper has not taken.
WAY A, EARLY LOOK: the output matrix (158 us) is the last work of a step. Token ids are ordered roughly by how common they are, and the common ones all lie in card 0's rows. Cut card 0's output launch in two: first 8192 rows (about 31 us), a tiny launch that writes the best id so far to the host, then the rest. The host reads the rows of layer 1 for that id at once. If the final token is that id, its rows had a head start of about 136 us (DERIVED: 173 us from start of the head to the known token, minus 37). A wrong guess costs 16 useless reads; the result never depends on it.
 Hit rate = share of tokens below the bound, because the final state is already known then (MEASURED on text, work/guess/cover.log): first 8192 rows 56 % (own new text, only 110 tokens), 57 % English prose, 72 % code, 74 to 78 % notes and C++; first 12288 rows 66 to 82 %. Sorted by measured frequency (needs a changed row order and an id table): 64 to 87 % for 8192.
 FORECAST: 0.57 to 0.77 x 136 - 6 = 72 to 99 us per new token on average (DERIVED). Median moves more than the average, always report both.
A + B: hits lose the whole 179 us, misses about 120: 145 to 160 us on average. Drafts would make both smaller: their rows are known a whole step before.
ORDER OF WORK: 1 log per step (free) | 2 way B, engine only, no new kernel; needs the coordinator's yes for 17.8 GB on the Samsung | 3 way A after it, one small kernel and a split launch.

## 09:55 64-byte lines for the sites: @lines (vj_hy41_site4_send64), build real24, CPU proved, not run on cards
@lines = @send with split's Line (core/hy41_line.hpp, one check word over 60 bytes) instead of 16-byte cells: 13,312 instead of 16,384 bytes to each peer. Own order of the values: 52 lanes of a wave keep their own column, the 12 other columns travel as fourth words and change lanes through `all`, which is free at that time: no more local memory (32,496 B), 58 registers, no spill.
SEPARATE MEMORY: a line left behind could pass as a 16-byte cell (16-bit check), so lines lie in row 1 of the same half of the box. Rows 1 to 7 are for several tokens at once: whoever puts drafts through sites must not combine that with @lines. The engine clears the line rows at the start of every entry.
CPU: work/site-lines-cpu.log, 216 cases equal to site4 in all memory, 2304 sent boxes compared value by value with a second write-up of the layout, any flipped bit of a line ends in status 1; lists 4,750,200 launches; waits, lost card, slots; gates 43 of 43; site, site4, site4_send byte-identical to real23.
FORECAST about 35 us a step, ESTIMATE: the link carries 19 % less on the 66 sites that it decides, minus about 0.2 us a site for the longer check (12 multiplications per look). Below 200: only in a bundle.
RUN READY: real24/run.sh NAME first = base @lean | @lines @lean | @lines @ahead | base @ahead; first one step, then a few, 110 new tokens, long. The trace of the base arm (windows 8:28, 1090:1120) is in the last entry of the same load, and lines ROWSTEP give idle and card time of every new step (the open 127 us). real23/trace.sh is then not needed.

## 2026-12-25 09:58 STATE BEFORE A LIKELY RESTART
- Card 0 hangs since 09:52:29 (core/acc1: page fault, single-card reset failed). real24first was refused by the queue, never ran (sec=0). Synth source: baf8bc7a, clean.
- FIRST RUN AFTER THE RESTART: `real24first` again (GO of the coordinator, one job): warm the file cache of part 1 with dd, then from synth/work
  `(MAXC=50 setsid nohup /srv/dev-bulk/builds/hy41/synth/real24/run.sh real24first first </dev/null > real24first.out 2>&1 &)`.
  MAXC is new in run.sh: the temperature the start waits for (default 45 C; idle memory was 47 C this morning).
- Then: ROWSTEP lines -> the unexplained 127 us (before ways A and B), trace -> GAPS-REAL.md with three gaps and who takes which.
- Way B: guess/copy_quarter.py copies the START of the table, all rows of layer 1, a quarter instead of the half that was allowed: only layer 1 waits.
  Goes to /srv/ai/work/hy41-engram-half/layer1-prefix.bin; valid only without `.part` (renamed after both sha256 agree). Interrupted: delete .part, start again.
- Open: guard refusal "lines not with several tokens"; engine switch for way B.

## 2026-12-25 10:15 WAY B READY ON THE CPU, ADDRESS PROOF, TEST FOR THE 127 us (synth 68f827c3)
- Copy done: /srv/ai/work/hy41-engram-half/layer1-prefix.bin, 8,909,697,024 bytes (a quarter: all rows of layer 1), sha256 of source and copy equal (README.json beside it), 94 GiB free. engram-copy.log.
- Engine: `--table-copy FILE` and arm form `@two` (needs @ahead). 12 of 16 rows of layer 1 from the copy, and the 48 later rows are submitted behind those of layer 1.
  No helper thread. Copy missing, damaged, on the same drive or too short: line "ENGRAM single table, @two has no effect: copy REASON", then as today. Arms without @two are unchanged.
- MEASURED on the CPU (table-copy-cpu.log, load 22 to 27, medians, 400 bursts per variant): today 356-370 us; 8 of 16 302-318; 8 of 16 + held back 270-284; 12 of 16 + held back 240-258. So -113 to -116 us.
  14 and 16 of 16 no better. Forecast for the step -115 us per new token (DERIVED: only if the cards idle that long, median 179). NOT measured on the cards.
- Address proof with the simulator of 10:06 (site-addr-sim.log, tools/hy41_site_addr_probe.cpp): site4_send64 and site4_send, 6 launches each (3 cards, data ending / beginning exactly with a page),
  status 0, all outputs bit-equal to site4, rc=0; control with a box one page short: rc=70 with the address. The times in that log mean nothing (one card with prepared peers).
- Guard: lines with 0, 2, 4, 8 tokens refused (lines-guard-cpu.log).
- The 127 us: hypothesis, NOT proved. In case `new` the given tokens are at positions 1-30, the new ones at 31-139. Attention costs 535 us more at 1090 than at 8 (blocks/best-*.tsv); linear up to the window of 512
  that is about 58 us of the 127 (DERIVED). Test added to real24/run.sh: case `given` = own140.i32 = prompt + the 109 tokens the model wrote itself, now as given tokens: same positions, same values, no wait for rows.
  new minus given = what the rows cost; given minus the first 30 = position. Its answer must be 14988, that of the last step of `new`.
- real25: only engine (sha e6b68960332583a4) and tests; use modules, lists of real24.

## 2026-12-25 10:20 CORRECTION and review
- Way B: the LAST run (final source, 10:11) gave 370 -> 302 us with 12 of 16 rows, only -68; the runs before -113 to -116. My report named only the better ones (the command had shown just the PASS lines).
  Forecast from now on 70 to 115 us (DERIVED). The card run decides. @two reviewed and CLEARED by the coordinator.
- Partner of @two + @lines: attn's small products block (own arm in the same load, nudge rule). real24first is started by the coordinator when the queue opens.
- Now: mixing sites with k = 2..4 rows (vj_hy41_site4_rows).

## 2026-12-25 10:45 real24b, trace, base with lin, GuS64
- real24b (rc=75, own heat limit 82 C at 138 s): @lines bit-equal in all cases that ran. @lean new 8013 -> 7961, given 7865 -> 7841, long 8315 -> 8306: 8 to 52 us (MEASURED, one round, no speed claim).
- THE 127 us ARE EXPLAINED (MEASURED, 109 ROWSTEP lines, case new against the same tokens given): 8108 against 7851 = 257 us, all of it waiting for the rows of layer 1. Step grows 1.31 us per us of idle card (corr. 0.80), 7866 at idle 0. Old 306 = about 58 position + 248 waiting (DERIVED).
- real24trace rc=0, 107 s: blocks/real24-8.*, real24-1090.*, ranking in GAPS-REAL.md. Without stamps 7834 short, 8419 in the long window, 1200 tokens 8358 token to token (base of 06:00).
- K-ROW SITES: rows4 build, site-rows-sim.log. Every byte equal to the one-row kernel, layer 0 and layers 5, 20, 40, cells and lines; control stops with rc=70. Own time without link 9.83 / 9.94 / 10.17 us for 1 / 2 / 3 rows (SIMULATED): the link decides. OPEN: guard rule for several rows, number to ffn, rows3.log.
- MERGED: hy41/attn 9f849cf7 (lin, new base).
- GuS64 = switch `gu64`: loader option ExpertPack::pair packs gate and up of every layer in tiles (also layer 15, two formats); buffers in FusedBuffers::gu64 (sums, then counters, zero at the start); guard rule in SynthGuard; build entries vj_hy41_gu_s64_*. All arms of one load have it or none (the engine refuses a mix). Not bit equal: nudge rule.
- Build /srv/dev-bulk/builds/hy41/synth/real26 (build.sh, run.sh), run order: base six | gu64 six | base speed | gu64 speed, one load each.

## 2026-12-25 12:00 GuS64 in the whole step (real26a base, real26b gu64), and why it fails on `code`
- SPEED (MEASURED, one load each): new tokens 7837.5 -> 7537.6 us, 1200 given tokens 8135.7 -> 7875.2. Second pair: real26c/d.
- RULE: largest logit difference gu64 / nudge: en 0.90 de 0.40 code 16.85 tool 1.43 zero 0.63 own 0.75. FAILS on code, so gu64 is NOT in the base. No best token changed in 144 positions.
- CAUSE (nudge_cause.py, flip_margin.py): one expert choice, position 33, layer 34: 308 out, 128 in. Their scores sigmoid + bias lie 1.45e-6 apart in the base (median of all choices 2.4e-3). Before it the error is 1.2 to 1.5 x the nudge, there it jumps 4.3e-4 -> 9.8e-3.
  code is the only text whose nudge flips nothing: all six texts 125 flips by the nudge, 79 by gu64.
- CPU REFERENCE (ref_dist.py, 12 positions a text): on code gu64 is nearer (largest difference 0.008) than base (0.140) and nudge (0.139): the reference chooses like gu64. AGAINST gu64: over all 48 positions its mean distance is 9.4e-4, base 5.1e-4, nudge 1.7e-3.
- NO SIGN OF A WRONG LAYER OR FORMAT (layer-error.log): growth of the error through each MoE half equal for nudge and gu64 in all 41 layers. The loader proof covered layers 1 to 16 only (no IQ3_S, IQ4_XS); all 41 now in gu64-weights-all.log.
- OPEN: spread of the nudge (8 bits on code, real26c): compare with logit_max.py logic. The rule is the owner's to change, not ours.
- NEXT after 13:00: merge split_q from split (126 us MEASURED by split, bit-equal).
- real26-chain.log: loader proof -> real26c -> real26d without supervision, stops at the first fault.

## 2026-12-25 12:05 Second pair and spread of the nudge (chain done, all rc 0)
- SPEED, two pairs of loads (MEASURED, load average 34 to 43): new tokens 7837.5 / 7825.4 -> 7537.6 / 7546.9 us (-300, -279); 1199 given tokens 8135.7 / 8148.9 -> 7875.2 / 7898.9 (-261, -250). Forecast 277.
- LOADER: all 41 layers, 288 experts byte-equal (gu64-weights-all.log).
- SPREAD on code (nudge-spread.log), 9 one-bit nudges, largest logit difference: 0.0043 0.0083 0.0085 | 0.80 | 1.49 1.65 1.65 1.65 1.65. gu64 0.1426. Against 3 of the 9 gu64 is above 3 x, against 6 below 1 x. 3 of 9 nudges make the very flip of gu64 (L34 at 33).
  The base run again in another load: 0 difference. Second nudge on the other five texts: gu64 / nudge at most 1.43.
- STATE: gu64 stays OUT of the base until the owner decides on the rule. Switch ready, engine hy41_engine2 in real26.
- split_q is NOT merged: excludes lin (coordinator 11:58). NEXT: VJ_VA_SLIDE from ds41 b9811fad (read first, off by default, bit-equal in the next load that runs anyway).
- Disk: dumps real26a, b, c about 5.5 GB on /srv/dev-bulk, which has under 10 GB free; delete after the owner's decision.

## 12-25 13:50 VJ_VA_SLIDE (dcc499d8), run real27slide, engine3 built from e0bb8439
- MEASURED: start 0x111000000000 (slide 34), context 2048: six texts byte-equal to real26a (all logits, 144 positions), tokens of all cases equal; new 7780.4, 1199 given 8101.7 us, 4 loads apart from the base, so no speed statement.
- CPU: slide/two.sh + cmp.py: 71727 launches at start 0x1000000000 and 0x3f9000000000 (k=127): 564849 words moved by exactly the slide, 505032 equal, 0 other (slide/cmp.log). Short context, base arm only.
- Counting: slide/count.py. Before: 7 faults in 159 starts. 67 starts in a row with the slide and no fault are needed before "it helps" is 95 % sure.
- Trace of launches issued twice (--twice) came out EMPTY: --stamp had no effect with @ahead. Fixed; not repeated, plain2 runs its own trace.
- Next: pair base / base@ram (join from plain) in one load.

## 12-25 13:45:12 ACCURACY DECISION ON gu64, FIXED BEFORE THE RUN (coordinator's rule, OPUS-LOOP.md)
- Nudges: nudge=1, 2, 3, 4, 5, 6, 7, 8 (lowest bit of embedding value N at position 0), the same for all six texts en, de, code, tool, zero, own. No other nudge counts, none is exchanged, none is repeated because of its value.
- Measure: per text the largest absolute logit difference to the unchanged base, over all 119k logits of the same 24 positions as in real26a (en 30-53, de 37-60, code 32-55, tool 219-242, zero 39-62, own 139-162). Median of eight = mean of the 4th and 5th value.
- Pass: gu64's largest difference <= 3 x that median in EVERY text, and no best token changed by gu64 at any of the 144 positions. One failure: gu64 stays out.
- Known before (honesty): gu64's six values (real26b: en 0.3651, de 0.0961, code 0.1426, tool 1.0641, zero 0.2129, own 0.3726) and of the 48 nudges only code nudge=1 (real26c). The other 47 are unknown. Older nudges (0, 7, 100, 500, 1000, 1700, 2400, 3071) do not count.
- Loads: base and gu64 cannot run in one load, the engine refuses arms with different weight orders. So one load base + 48 nudges, one load gu64; the base is byte-equal between loads (real26a, real26c code, real27slide).
