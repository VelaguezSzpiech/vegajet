# PARKED by the user, 26 Dec 20:11. Everything below is history until the user resumes. State: HANDOFF.md

# USER, 26 Dec 20:09: "[quote removed]". Draft training STOPPED before fit A began; do not restart without the user. Recordings kept.

# USER ORDER, 26 Dec 20:01 (newest, wins)
1. The 92-slot chat test is PARKED behind the draft training pipeline. No exception at the gate, no card run; merge4e stays ready.
2. The kernel hill climb is PAUSED: no kernel work, no RANK for kernels, until the first training result is there.
3. The draft training test runs to its end first. The run with new novel places at 1M (words1mn) stays in the queue.
4. If training ends at about 90 to 96 tok/s and a last push is needed, only big parts that grow with wide steps: routed FFN; serial work of card 0 / balance; draft overhead (2.3 ms a step); sparse index. Nothing under a millisecond.

## Before any new method (supervisor, 26 Dec 20:06; before PROVE, for kernels, drafts and training alike)
1. CEILING first: if the idea worked perfectly, how many tok/s on the clean 1M set (BUDGET-100 replay)? Under +3 tok/s: do not start.
2. CHEAPEST KILL TEST first, with the stop rule written before it.
3. TEXT CHECK: a speed or acceptance number counts only with under 10 % repeated 8-word pieces.
4. Two misses with the same cause close the whole direction, not only the variant.

# USER GOAL, 26 Dec 18:13: "[quote removed]"
Read by the coordinator as: real prose WITH drafts at 1M, 100 tok/s on the scoreboard average (today 81.9 = 12.2 ms per word; 100 = 10.0 ms). Plain decode stays lossless, scoreboard rules unchanged. The 20,000-word TEST of draft training is started on this (user was asked and answered with the goal); full training, a trained draft as default, and anything that loosens what counts as a right word still need the user.

# USER ORDERS, 26 Dec 11:17 (replace the speed goals in GOAL.md, GOAL-PATHS.md, COMMON.md, TRACK.md)
1. NORTH STAR: real-prose DRAFTED speed at 1M, as high as it will cleanly go. The goal of 150 tok/s raw is DROPPED; plain decode stays 100 % lossless.
2. SCOREBOARD: real prose only, short context and 1M, plain and drafted. Repeated-step speeds are out of targets and status tables. Every 1M run on real prose logs RAM expert fetches per token and wait in ms per token.
3. Merge the new default once its audit passes. Right after that: clear what keeps 188 slots + 8-bit matrices (p8, exact) from being the default.

# RESET by the user, 2026-12-25 14:0x. ONE track at a time, in this order. Replaces GOAL-PATHS racers and the 50 us JOIN rule
1. STABILITY: 40 GB free on /srv/dev-bulk; start-fault fix, 10 starts in a row without a fault. No speed run before that (mega16, already on the cards, finishes).
2. RAW DECODE at 1,200: live counters, only the 2 to 3 largest multi-ms buckets, nothing under 1 ms. Audit: (a) measured ms, (b) floor of bytes + sync including the index, (c) software overhead. Dense layout p8 first. r64 copy is out. If 6.67 ms cannot be reached losslessly: stop, give the user reversible weight/precision options.
3. ADAPTIVE DRAFTS: raw fallback at low confidence, 2 to 4 rows on medium, 6 and more on easy text; prose never below raw. Two verify-kernel attempts in a row under 1 ms on the card: stop verify kernels.
4. PROMPT: 8-bit products (approved, off by default) with quality check against FP; is the 20-layer causal encoder-decoder shortcut active or usable?
Gating: every candidate first in a quick one-card test on the real card, then three cards. No work is promoted on a forecast alone.
Different wording with drafts is approved IF the first differing token is a near tie (log largest logit difference and top-1/top-2 margin).

## Facts for the tracks (coordinator, 14:12)
TRACK 2 audit, one row, 1,200 tokens, mega15e arm 3 (main/work/overnight/audit.py): step MEASURED 11.07-11.11 ms (10.91 inside the trace), WITH the r64 copy that goes out. On the critical path: attention matrices 3.20 ms (q_a+kv 1.04, q_b 0.76, o_a+o_b 1.40), experts 3.11 (routed 2.29, shared 0.82), small kernels 3.12 (norms/posts/prepare 1.14, attention core 1.12, index 0.47, router 0.40), copies+sending+waiting+gaps 1.15, host 0.15. 588 to 684 launches per card.
Floor: weights read per token 5.70 GB fixed + 1.53 GB experts = 7.23 GB (from the file), 2.41 GB per card, 2.86 ms at 842 GB/s; dependent launch ends and exchanges about 1.1 ms (ESTIMATE from measured single costs); about 4 ms in all. RAM fetches on natural text are not in it.
TRACK 4 (paper arXiv 2609.19969, 2.2 and 3.2.2): the decoder half (layers 20-39) needs only the LAST 128 prompt tokens; its global KV and indexer K come from the output of layer 19 through the projections of layer 20. Local window KV is cut at the start of the replay: approximate, but the makers do it and trained for it. Our engine runs all 40 layers for all tokens (ds41_iq1m_tile.hpp:493 cuts only layer 39): NOT ACTIVE, usable. 1,200 tokens: 26,560 instead of 48,000 token-layers, -45 % (DERIVED, about 870 tok/s without 8-bit). Off by default, quality check against the full prompt.

## TRACK 2 verdict (coordinator, 14:30; DERIVED from MEASURED launch times, main/work/overnight/raw_limits.py; base of the graph 10.73 ms, the real step is 11.1)
All dense products at launch cost only: 8.27 ms. Dense x0.6: 9.3. Dense x0.45: 8.9; plus routed experts x0.5: 8.0; plus attention core x0.5 and small kernels at 4.5 us: 7.0. Lossless targets all together 7.5 to 7.75 (ARCHITECT-1.md). 6.67 ms only with dense x0.3 AND routed x0.35 AND the rest halved.
So: no more kernels for raw decode except the p8 card test (named by the user) and, if it wins, p8 for the shared expert and the head. The user decides on lossy options.
