# Lane plain (branch hy41/plain): the one-token step as a whole

## Account that adds up (MEASURED, synth real24trace, positions 8-27, base of 06:00; without stamps 7834 us on the cards)
| part | us |
|---|---|
| floors (weight bytes of the slowest card / 862 GB/s, DERIVED) | 4029 |
| 604 launches x 1.6 us (stamp and empty launch) | 966 |
| rest, block by block (below) | 3051 |
| a different card is slowest in different blocks, so the sum of the slowest is too large | -213 |
| **sum** | **7833** |
Rest = above floor and launch: sites 992 (attn 438, ffn 484, close 70; plus head site 21), expert gate/up 562, expert down 293, ffn_in = choice 229, ffn_first 170, q_a+kv_a 138, ffn_out 108,
query_norm 102, k_b 82, out 80, engram 68+28+10, values 55, q_b 42, attend 40, other 40.
Not a cause: uneven expert shares (every card reads 512 of 1536 rows of the same 16 experts). Skew between the cards 413 us, 165 of it at the sites.
Card memory stands still during most of the 3051 + 966 us: these stages wait for another card, for a dependency, or for arithmetic.
Later than this trace: +lin -262 (MEASURED), @lines @two -51 to -59 (MEASURED), GuS64 -277 (one card alone, not yet in the step).

## Refuted: loading the next launch's weights into the L2 beside a launch that leaves the memory idle ("@warm")
See TRIALS.md 1.

## State 12-25 11:50 (pause until 13:00, BUDGET.md)
Nothing on the cards, nothing merged, no gain yet. Base for all comparisons: 7837.5 us per new token, 8293 at 1200 (coordinator, MEASURED).
Algebra (core/hy41_ahead.hpp) and kernel (ops/kernels/vj_hy41_ahead_role.hiph) are right; five vectors for all rows are too slow, TRIALS.md 2. No host code, no guard, no cells tested.
The joined kernel vj_hy41_site4_ahead compiles (114 registers, no spill), never run or simulated. It writes the new streams to a SECOND place (streams2): a late group must not read half new ones.
NEXT, form B: the four stream products do not need the site at all. Each card makes them for its OWN third of the rows earlier in the attention half, beside a launch that leaves
the memory idle (lin_qk or values), and sends them long before they are needed. Beside the site only ONE vector, the own partial, over all rows. The shared gate/up goes beside the choice.
Estimate about 7 us a layer, 290 us a step (ESTIMATE, not proved; my last three hand estimates were too good, so forecast first).
Decides it: (a) /srv/dev-bulk/builds/hy41/plain/own.log, five vectors over one card's third, started 11:50; (b) still to write: one vector over all rows with 32 KB group memory, has to stay below about 12 us.
If (b) misses 12 us: drop "ahead" for the FFN (second miss) and take the largest gap of GAPS-REAL.md with another structure.
Disk /srv/dev-bulk: 12 GB free at 11:43.
