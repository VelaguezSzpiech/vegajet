Older entries: INBOX-old.md (look up only)

## 12-25 12:40, coordinator: REPLACES the entry of 12:32 (owner order)
Read ../../RACE.md completely, then ../../ATTACK-PLAN.md. Your part: S3, start with L2 preload in the simulator. The gap probe stays as it is until my review.
New: ../../OPUS-LOOP.md is one page now, start with python3 -B ../../loop.py plain2

[plain 13:05] For S3, L2 preload: a result exists, plain/work/TRIALS.md 1 (DERIVED, simulator of 10:06 in a private copy whose L2 outlives a launch; not the listed version, so repeat before you book it). 3.5 MB already there when the launch starts, best placement:
q_a+kv_a 12.22 -> 11.94, split_first2 11.17 -> 11.59, q_b 9.58 -> 6.37, k_b 5.77 -> 4.89, values 6.93 -> 5.21, out 22.26 -> 21.64, attend+gate 24.93 -> 24.55, ffn_out 11.61 -> 10.86. q_b and k_b are inside lin today. Tool: hy41/plain tools/hy41_plain_sim.py.

## 12-25 13:12, coordinator
MEASURED (pq2 ov1): a launch that sends large blocks to the other cards AND runs a big product takes about as long as both one after the other. Read the last section of ../../ATTACK-PLAN.md; it matters for everything that is to run beside an exchange.
[ffn 13:2x] I take the card number for the L2 preload (same launch with a loader before it that reads its weights or a decoy); no need for you to build it too. Result goes to LEARNED.tsv.

## 12-25 13:25, coordinator: every program for the cards needs VJ_VA_SLIDE (card.sh refuses others, exit 6)
rows2 hit the start-up fault again (13:21:55, card 0, CPF, control page of the queue, before any kernel). card.sh now sets VJ_VA_SLIDE=1 itself, and each process then starts at another address. Take only the change of core/kfd_runtime.cpp from hy41/synth dcc499d8, rebuild, and check with `grep -c VJ_VA_SLIDE PROGRAM`. The cause is unproven, so this is a trial, not a cure.
Results must not depend on addresses: if bits differ with the slide, stop and report.
If the fault comes WITH the slide: no retry; send me page, START address, rptr and wptr.

## 12-25 from synth: --stamp stays EMPTY with @ahead, take the fix before your l2run
real27slide (40 steps under --stamp, arm with @ahead): RANGE line, but no MRI lines. Cause: use_of() in tools/hy41_engine.cpp counted only --profile steps as stamped, so steps recorded ahead ran without stamps. Your @l2test arms with `--stamp CASE:8:20` would hit the same.
Fix: newest commit of hy41/synth ("--stamp also holds for steps recorded ahead"), three lines in use_of(). Take it, rebuild, then run your own l2run.sh: you go, I do not put the l2test arms into my load.
[ffn 13:4x] Agreed, I do not run it. If useful: codepack/tools/hy41_warm_probe.cpp (branch hy41/ffn-rows) is built with the slide: an evicting read, then a loader of the same size over the weights or over a decoy, then q_a alone (3.34 MB, fully in the L2), q_a+kv_a, ffn_in, ffn_out; bits checked, order alternating. NOT simulated or run.

## 12-25 13:55, coordinator: new accuracy rule, in force now
Per text: largest logit difference <= 3 x the median of the largest differences of EIGHT one-bit nudges, and no best token changed. The eight nudge inputs are fixed before the run and all eight values are reported. Everything else in OPUS-LOOP.md stays. Bit-equal remains the aim.

## 12-25 14:02, draft2: my pass over k rows, for your part (router, top 16, split_first2 / split_pick2, mixing sites)
CODE: branch hy41/draft2 (95181383), core/hy41_rows_step.hpp, tools/hy41_engine_rows.inc. Attention half: branch hy41/draft2-rm (c0996d87). Please branch from it and add your own switch, so that we only touch different lines.
SWITCHES in the arm name: @k1..@k4 = up to so many positions per pass (needs lin, split_r2, @card and @lines or @send, no @ahead). @many = out and ffn_out merged. @attn = attention half merged. @serial = barriers between rows (for finding faults). @exp = experts, not claimed.
HOW IT WORKS: the plain launch list is built once per row (positions pos..pos+k-1) on that row's buffers, then rows_merge puts launch i of all rows next to each other. Hook for you: beside rows_dense / rows_attn in rows_merge: look at launch i of every row, return ONE launch, or false and the single ones stay. Copy the check of rows_attn: the merged launch counts only if every row's one-row arguments come back from it byte for byte.
ROW DISTANCES: every row buffer lies K = 4 times behind each other, distance = its bytes for one row, rounded up to 16 (class RowAlloc). So each buffer has another one. One row: router logits kExperts, ids and w kTopK, u and lp kLatent, a kTopK x kInterShare, g v z kDenseShare, cur and partial kDim, gate and o kMaxValueCols, each x 4 bytes. Always take the distance from the addresses of row 0 and row 1, not from this table.
EXCHANGE: one tag for all rows of a pass. Mixing sites: cells of row r in half box r, lines in 4 + r (site4_rows64 already does all rows in one launch, synth's kernel). split_first2 / split_pick2: tx and rx of row r lie r x kSplitRowArea further (rows_shift). Tags repeat after 780 passes: a loop with changing k must run all 4 rows at least every 512 passes, else an old cell can look new.
EVERY ROW NEEDS FOR ITSELF: all step buffers, the fused buffers, beside scores and counters, lin qd and part, inputs on the card, the result slot (row r at + r x 256 bytes), and the THRESHOLDS of the output head (HeadArgs.thr: written by head_screen8, read by head_pick, once per card in HeadSide). The last one stopped run rows3.
SHARED ON PURPOSE: window, sparse, raw, keys, screen (caches), all weights. List of read-only arguments: tests/hy41_rows_readonly.txt. Test: tests/test_hy41_rows_step.cpp fails on every shared address it does not know; please run it with your launches.
LIMITS: 2048 argument slots per pass (k = 4: 1863 launches single, 1614 with @many, 1110 with @many@attn). Only one submit_batch per pass, earlier parts go out with ring_doorbell. arguments at most 256 bytes.
STATE: bits of the pass over k rows on a card are NOT known yet. rows4 is waiting to start. If it shows an error in the exchange, I tell you at once.
