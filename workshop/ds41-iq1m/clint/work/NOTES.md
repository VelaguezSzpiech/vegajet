# UPDATE 100 — FINAL HANDOVER to clmega, 2026-12-25 00:34
You now own overnight/staging. No promotions this round: staging clean 1e041ffd; iq1m/clint clean 68d2702c, merge_gate from 26c75802 and check-lane PASS. No push. Independent audit still required.

**Only live job:** clint-rewind1200.service, already waiting when shutdown ordered, left intact. S302 diagnostic ONLY, build clint/work/r2/iq = 68d2702c (unchanged 95 kernels of cl_load), 1200, m=1,2,3,4,6, one rep each, all layers. Exact next commands from project root:
```
journalctl --user -u clint-rewind1200 -n 25 --no-pager | cut -c1-220
rg 'rewind1200' CARD-LOG.tsv; rg 'EXACT|FAIL|evicted_ms|comparison|reference|peak memory' clint/work/cards/rewind1200.log | tail -16
python3 -I gate/parity.py clint/work/cards/rewind1200.log 1200
```
Wait for rc=0, 5 EXACT PASS, parity PASS and 3 zero evictions. If failure, diagnose first, no auto retry. No speed credit. 68d2702c adds diagnostic VerifyTx::rewind_scalar: begin before free scalar reference and before each width-specific forced pass, restore after each, compare 40-layer host/device snapshot with prompt. CPU test_iq_prefill_flow_m6 PASS at 254 (ring wrap 6/1/6, early and double rewind refused); --dry/preflight PASS. Card result PENDING. Port the diagnostic only if validated, adapting iq_prefill_decode.cpp around your 99c75c06 per-width checks. Do NOT infer m1 exact from m6: differing prefixes exist. Your 50b67416 taken as e4573e77; independent 16 KiB reader test failed old, passes new. Flow cee9b635 also changes offsets, keep one shared layout.

Shared gate/parity.py now detects incomplete 40-layer traces, legacy FLOWW p=pos+row, and corruption of an early repetition masked by clean final records. 18/18 controls via `python3 -B gate/parity_faults.py clint/work/tmp gate/parity.py`; parity81p16 and clload/load2 pass. Use one position and one configuration per dump, not mixed timing arms. Standalone late-switch guard c240e455 + 6a97e828; port load-only settings only (preserve actual dynamic selector). No independent speed claims. Do not retry cl_load_16_3B or cl_load_1200_2B (UPDATE 99). mega4 fails scalar router and short m6 self, no promotion. New speed comparisons only one load, paired, 16 and 1200; no lossy variants. No other jobs from clint.

# Earlier notes (superseded)
## Round 1, 2026-12-25 00:18 — current, supersedes all earlier sections
- No promotion. Staging 1e041ffd unchanged; lane iq1m/clint 6a97e828 clean. Correctness commits fe9ba3ff and 6a97e828 (equivalent standalone guard c240e455 + 6a97e828), mock upload alignment afbc0276. Gate PASS from 26c75802. Shared gate/parity.py and parity_faults.py live outside git. Independent audit pending.
- 81e9bdae binary (main/work/step/ov_81e9bdae/commit; CARD-LOG records lane HEAD, not binary) parity81p16 MEASURED PASS rc0 640 WINF/FLOWW + 640 FLOWL, 16 row comparisons, EXACT 5/5, evicted_ms=0 x3. Mixed tags: 544 FLOWW absolute p=pos+row and 96 WINF p=pos. 15/15 CPU parity controls as expected. No long parity log for this build.
- Queue CANCELLED cl_load_16_3B and main cl_load_1200_2B at 00:16:35 before execution. No services/jobs remain from us. Explained 3B via card.sh explain, coordinator notified about inherited main 2B (.log.lost2). NO automatic retries: check main reply first. First pair and long control in TRIALS.md. If authorized use a fresh name, not old arms2.sh. cmp.py deliberately refuses failed/incomplete logs. For new comparisons S302; preserve S315 only to complete previous comparison. Recheck preflight, --dry and latest INBOX / UPDATE 98 before any admission. run-arm.sh now checks base, runs --dry, uses VJ_KIND for exact; clean only for approved combined runs.
- mega4-p16/1200 both failed router in first scalar reference, plus p16 M6 all-on self 0/4. No speed credit. clmega owns fix. For long EXACT do not book m6 as m1: clmega 99c75c06 requires byte-identical prefixes for a shared reference. New VJ_FLOW_KA_VRAM load guard assumes clmega uses VJ_FLOW_OPT bit at runtime, not flow's setenv AB variant. clprefill has outstanding p667 index differences. Await corrected combined evidence and separate audit.

## Round 1, 2026-12-24 23:52 (historical)
- UPDATE 93: see ../../GOAL.md. UPDATE 92: S302/30.2 for new comparisons, finish existing load pair on S315. Do not mix placements. UPDATE 91: use systemd-run --user for long jobs. No push. Staging still 1e041ffd; iq1m/clint afbc0276 includes trial-load + fe9ba3ff guard + aligned mock. Standalone guard c240e455 on clint-guards. Gate PASS, CPU results in TRIALS.md. No independent signoff yet.
- Direct coordinator order: shared ../../gate/parity.py (not a git tree) now requires all 40 layers even after first flip, accounts for legacy FLOWW p=pos+row vs WINF p=pos, requires matching reference/route counts and every row. `cd ../..; python3 -B gate/parity_faults.py clint/work/tmp gate/parity.py` 15/15. WINF source fix already in 8a4eaebe. No proof of parity on 81e9bdae until cards/parity81p16.log finishes. Check gpuq status and logs first; do not duplicate or cancel jobs. `python3 -I ../../gate/parity.py cards/parity81p16.log 16`.
- Prior shell DID survive: main/work/cards/cl_load_16_1A and 2B both finished, m6 slower in first pair (TRIALS.md), 1200 1A/2B running via inherited arms2 PID 1147176. No new arms2 calls (hides output). Reverse 16 3B/4A via user service clint-load-reverse to clint/work/cards. `python3 -I cmp.py load 16` now reads both dirs and refuses incomplete arms. Do not promote until reverse comparison, 1200, exact, parity + separate audit. cl_flow_16_1A historical prefill comparison FAIL disqualifies that arm under tightened cmp.py.
- New calls: systemd-run --user --collect --unit=clint-UNIQUE --working-directory="$PWD"[quote removed]"one sentence" /bin/bash run-arm.sh BUILD NAME POS parity|clean. Use S302 by default. Per-lane maximum two outstanding. parity81p1200 was NOT submitted (no log, RAM wait ended); after room, check first, then submit. No running service for that one. Diagnostic timing not clean.
- clmega 0527cfc4 passes gate; its two arms both use packed dense so cannot prove that layout. clprefill dbb76316 passes gate but 1200 not exact. No merge on either.

## Prior handover (historical)
Role: only writer of main/work/staging (branch overnight/staging). Never touch iq1m/main or main/src. Rules: ../CLAUDE-LEADS.md, UPDATEs in ../COMMON.md, orders in work/INBOX.md.
Take a lane's work only if all checks pass AND it is faster beyond the p25-p75 spread in at least one case and slower in none (neutral only if a later proven step needs it). Else write numbers to the lane's and its lead's INBOX.md.
All paths below are under /srv/dev/projects/ds41-iq1m.

## In staging (HEAD 1e041ffd, worktree clean)
- eb74326d, 81e9bdae = flow bc115548 + 17fed13b (40-layer chain, prebuilt packet lists). Proofs flow-chain-all40, flow-aql-pipeline; merge_gate PASS (also with the gate of 23:2x).
  MEASURED one row / six rows: pos16 15.41/39.21 -> 13.77/37.24 ms (A B B A, 41 reps, exact 1,2,3,4,6 rows PASS); pos1200 18.65/45.69 -> 17.11/43.33 (ONE pair, exact 6 rows PASS). Place S315, 31.5 GiB. Line is in OVERNIGHT_REPORT.md.
- 1e041ffd eviction check needs one KFD stats entry per GPUQ_CARDS card (3 for whole runs). "Proof: none" (measuring code). test_ram_eviction PASS; no card run of its own.

## Waiting for a merge (branches in clint/src)
1. trial-load 8a4eaebe (on 1e041ffd): clload's faster loader a97cb44f, early end of heat pause 024df5e0, WINF print tag d1d8db0c. Messages got "Proof: none ..." lines; merge_gate PASS. Built: main/work/step/cl_load. Load 108.9 -> 74.0 s (MEASURED by clload).
   Lacks: whole-step A/B and exact. Have only cl_load_16_1A (A = ov_81e9bdae: 13.81/37.37, exact PASS). B at 16 and A,B at 1200 missing.
   My queued jobs hang on my shell and end with me. Restart (skips finished logs):
     cd /srv/dev/projects/ds41-iq1m; bash clint/work/arms2.sh load ov_81e9bdae cl_load 16 1A 2B; bash clint/work/arms2.sh load ov_81e9bdae cl_load 1200 1A 2B
   Accept if exact passes and the step is not slower: `git -C main/work/staging merge --ff-only trial-load`.
2. trial-csa d6bfe44e: csa M=6 t3 (0f32d928, d3ce66c8) on flow. Kernel-only 10.7 us/layer (forecast -0.43 ms at six rows). Built cl_csa (on 81e9bdae). Gate PASSed before the "block" rule; re-run it. No step measurement. It is also inside clmega's combined run.
3. csa 975195e0 (M=1 raw selection): conflicts with flow (flow_m6.hpp need_union; kfd_backend chain). Sent back to csa/clkern to rebase.
4. trial-attn 3950d9c9: attn 22197b16 in-place dense (forecast -0.7..-1.4 ms at six rows). Cherry-picks cleanly, gate PASSed (before "block" rule). Built cl_attn (on 81e9bdae). No step measurement. In clmega's run too.
5. trial-experts f0190b8b: experts 32ff6974, f7a51683 with my conflict resolution in core/ds41_iq1m_prefill_m6.hpp (two launch lambdas: block argument + call_resolve_kernel). Gate PASSed (before "block" rule). Not built. Expected whole-step gain about 0.02 ms: probably stays out.
6. clunlock 954b6edb (sum tables, VJ_IQ_PLANAR=1, own process per arm): clunlock submits its own before/after runs; merge only after they pass.
7. clmega: combined run of all switches (clmega/work/FIXES.md, TRIALS.md, cards/*.eval). Coordinator: no separate full runs for what is in it; take from its result, then exact at 1200. mega3-p16 failed (ADDRESS CHECK FAIL post_y_m6, argument byte 104).

## Merge procedure
  cd /srv/dev/projects/ds41-iq1m/clint/src; export TMPDIR=$PWD/../work/gtmp
  git checkout -B iq1m/clint overnight/staging
  git -c user.name=VegaJet_Coordinator -c user.email=vegajet@local cherry-pick <commits>
  python3 -B ../../gate/merge_gate.py . overnight/staging HEAD
  SRC=$PWD nice bash ../work/build.sh <name>        # -j2 copy of main/work/step/build.sh; takes about 3-5 min
  cd ../..; bash clint/work/arms2.sh <tag> <base build> <new build> 16 1A 2B 3B 4A ; same with 1200
     (41 reps, VJ_IQ_EXACT=1, S315 place, 31.5 GiB; summary by clint/work/cmp.py; logs main/work/cards/cl_<tag>_<pos>_<arm>.log. Do 1A 2B first, 3B 4A only if promising.)
     Exact: at 16 five "EXACT ... PASS" lines (m=1,2,3,4,6), at 1200 one (m=6).
  git -C main/work/staging merge --ff-only <commit>
  One line in ../../OVERNIGHT_REPORT.md (times + commit); tell clmri (INBOX), and flow/clstep/clmega when the base changes.

## Open orders (work/INBOX.md)
A. Parity check (COORDINATOR 23:27): since 8e886b4b the window rows of 34 layers were printed as FLOWW; gate/parity.py reads only WINF and silently skipped them. (1) d1d8db0c into staging (part of trial-load; can be cherry-picked alone, add a "Proof: none <reason>" line). (2) Make gate/parity.py FAIL when any of the 40 layers is missing. (3) Run parity once on merged state with a log that has all layers; none known: add VJ_IQ_LAYER_DUMP=1 to the next run (run.sh then calls parity.py). Until then merges rest on the exact check. Not done.
B. Switch refusal (COORDINATOR 23:31, from noram): VJ_IQ1S_Q8_DOT4 set after enable_flow_m6 silently leaves the exact kernels, also under --no-fallback. Every switch read once at load must refuse a later change (or print that it is ineffective and end under --no-fallback); check VJ_IQ_PLANAR, VJ_IQ_EXPERT_ORDER, VJ_FLOW_*. Small commit into staging, no card run of its own. Not done.

## Traps
- Card queue waits of 10 to 40 min; one full run is about 145 s (130 s loading). Never two arms in one 300 s lease with the old loader.
- card.sh needs a description (run.sh writes one; VJ_DESC overrides). A lost queue place leaves a short log; arms2.sh moves it to .lostN and retries.
- cpu_load 20 to 50 from other lanes: compare only alternating arms, never old runs.
- "prefill comparison FAIL" with empty text = KFD eviction or teardown at the end; the SPREAD/EXACT lines before it stand (seen once, cl_flow_16_1A).
- "G2 parity(FLOW vs 6xM1)" relL2 about 2e-2 at m=3/4/6 appears in accepted builds too; the exact check is the criterion.
- build.sh with SRC set records HEAD of clint/src in step/<name>/commit; do not move HEAD while it builds.
