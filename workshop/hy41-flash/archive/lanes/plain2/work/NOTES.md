# HANDOVER 12-25 14:15 (lane stopped by the coordinator, owner's new priorities). Branch hy41/plain2, 3dbc5d0f
1. L2 PRELOAD: OPEN, no card number. l2_first ran (rc=0, all 6 EXACT lines 0 differ, slide on). l2_trace was cancelled in the queue before it started. The DROP entry in LEARNED.tsv still rests on the simulator only.
   Resume (coordinator's yes first): from work/ `setsid nohup ./l2chain2.sh > l2chain2.log 2>&1 &` = l2run.sh l2_trace trace, then l2eval.py. Rule: below 2.5 us per launch closed as MEASURED, then correct LEARNED.tsv; otherwise reopen the design.
   Build: /srv/dev-bulk/builds/hy41/plain2/l2test (contains hy41/synth 85163e4b). The step times in l2_first.log are no result (4 to 6 steps).
2. PM4 / launch gap: PARKED, not refuted. How to resume: section "GAP PROBE PARKED" below. gap1.sh is not to be run.
3. ROUTER AND CHOICE FOR k ROWS: handed to draft2 (their INBOX). Kernels vj_hy41_split_first2_rows, vj_hy41_split_pick2_rows, core/hy41_split_rows.hpp, core/hy41_split_rows_abi.hpp, tests/test_hy41_split_rows.cpp.
   CPU PASS for k 1 to 4 (work/rows_test.sh). No simulated time (rows_sim.py stopped before its first result), no strict gate on the new modules, not in rows_merge, never on a card.
4. Idea, not started: shared gate/up beside the choice instead of in split_first2. Simulator: split_first2 11.08 -> 8.96 us without it, at best about 87 us a step (ESTIMATE); whether the choice launch gets longer was not simulated.

# Lane plain2: decode step without drafts (race with plain, decode3). Branch hy41/plain2 from hy41/synth 6d438046
Idea: idle time of the card memory between stages (starts, meetings, ends) is the step's largest loss. Three ways: shorter starts (command program), launches
that overlap, weights read into level 2 by a launch that waits anyway. Limits: work/bound.py (DERIVED), timeline: work/model.py.

## Built (commit 2282a296)
- core/kfd_pm4.hpp encoder, core/kfd_pm4_queue.hpp packs the recorded launches of a window or part, core/kfd_pm4_check.hpp own decoder. Off by default:
  Device::pm4_prepare (after all code is loaded and packed, before the queues are active), pm4_use(card, on, strict). strict = every program is read back
  from the card, decoded, compared; what fails is not submitted. Not strict = the window goes the old way and is counted.
- VJ_QUEUE_DESCRIBED=1 (environment, default off): fields of amd_queue_t that AMD's runtime sets and ours leaves at zero.
- CPU: work/pm4test.sh -> pm4test.log. Every single flipped bit of a program is found.

## READY-CARDS: gap test, one card, NOT STARTED, waits for the coordinator's review
Program tools/hy41_gap.cpp, kernels ops/kernels/vj_hy41_gap.hip, script work/gap.sh, proof src/proofs/plain2-launch-gap. Simulated run: work/gapsim.log.
- NEW for this machine: PM4 commands in a vendor AQL packet; the described queue. Neither has ever run on these cards.
- Bounds: four commands allowed, none can wait for memory; program at most 512 KiB; every kernel has a fixed number of steps, no group waits for another;
  host waits at most 1 s a batch, processes at most 20 and 40 s with 10 s between them, job 90 s. A process ends at the first wrong value.
- A command that hangs the card's command processor cannot be ended from inside: then the queue is destroyed with the process, in the worst case that card is reset.

## STATE 12-25 (pause until after 13:00, BUDGET.md)
- Gap probe d6d2582e: NO GO from the coordinator (12-25, before 13:00). DO NOT START before the coordinator's word; the review follows after 13:00.
  The run line for card 0 with everything in one job is VOID. Reason: this morning the single-card reset of card 0 failed and the PC had to be restarted.
- TO CHANGE FIRST after 13:00: (a) card 2, not card 0; (b) two jobs. Run 1: described queue and level 2 fetch only, no PM4 (gap.sh without P and R, so
  pm4_prepare is never called). Run 2: command program, only after run 1 has been read, starting with ONE launch in one program, then chains.
  Then rebuild, card_gate, new run lines to the coordinator.
- No engine connection before 13:00.
- work/gapsim2.log: repeat of the simulated run with the 14 us wait (runs without me; wanted: PASS hy41_gap, rc=0). The run with the 4 us wait passed (gapsim.log).
- Experiment with a private simulator copy (l2sim.log, no forecast): weights in level 2 gain in_sub8 0.87 us, in4 0.23 us, the same from 1 to 3 MB.
- NEXT: (1) merge the newest hy41/synth, (2) switch in tools/hy41_engine.cpp: pm4_prepare after pack_loaded_code, before activate_compute_ranks; pm4_use per arm
  (own name, e.g. @prog), print pm4_count at the end, refuse the arm if anything was refused; (3) lists of the real step through the checker on the CPU;
  (4) after the probe's result: one step on three cards bit-equal, then speed against the base in one load.

## 12-25 STATE for S3 and the gap probe
READY-CARDS (each waits for the coordinator's word, new program on the cards):
1. work/l2run.sh l2_first first, read it (every EXACT line 0 differ), then work/l2run.sh l2_trace trace, then l2eval.py work/cards/l2_trace.log. Build plain2/l2test. Decides the L2 preload (186 to 371 us).
2. Gap probe run 1, no PM4, card 2: gap1.sh. Run 2 (command program) waits for the owner's yes and still needs its form "[quote removed]".
Gap probe, three points of the review, closed on the CPU (a8a7192f, pm4test.log):
- COMPUTE_RESOURCE_LIMITS: the driver zeroes the whole MQD (init_mqd) and touches only the SIMD distribution bits of this register; now written as 0 in every program, the checker allows only 0.
- L2: the first launch of a window (scope SYSTEM) now writes back and empties the L2 itself (TC_WB, TC_ACTION; soc15d.h), so it no longer matters what the call packet does. Later parts are as strong as the launches they replace.
- Counters: 20,854 parts, programs and old launches mixed over 6000 windows: staged_packets and argument slots count launches, ahead.end counts packets, aql_wait_space sees exactly what is unread.
PRICE of the gap: 212 us (ESTIMATE) = 2.8 % of a step.
Routed_up split: dropped as a forecast, 80 us at best (TRIALS).

## 12-25 GAP PROBE PARKED by the coordinator (not refuted, nothing ran on a card). Replaces every READY-CARDS line about gap1 and gap2 above
To resume: the owner must say yes to command programs (PM4) and the coordinator must reopen it. Code: core/kfd_pm4*.hpp, hooks in kfd_ahead.hpp and kfd_runtime.cpp (off unless pm4_prepare and pm4_use are called), tools/hy41_gap.cpp. First merge hy41/synth, run work/pm4test.sh (6000 windows, every damaged bit found) and work/gap_build.sh (ends with hy41_gap --cpu PASS). Then work/gap2.sh on card 2 only: process 1 runs programs of ONE launch, process 2 the chains and only if process 1 and the kernel log are clean. The question it answers: gap inside a program at most 0.6 us at 60 groups, against 0.80 to 0.96 us on the queue. Claim 212 us a step, ESTIMATE. gap1.sh measures none of it and is not to be run.
