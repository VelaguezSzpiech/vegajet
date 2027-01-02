# Ideas, ranked by forecast gain x probability per hour (2026-12-24 22:40)
Base: trace clmri/work/traces/a.tsv, build 26c75802, one row, position 16, 4 steps (MEASURED); kernel numbers from clunlock/work/cards.
| # | Idea | Forecast | P | Owner | State |
|---|---|---|---|---|---|
| 1 | IQ1_S column-split sum tables | six rows 3.8 ms, one row 0.27 ms, prefill 0.57 ms/token (DERIVED) | 0.8 | clunlock | wired, engine test queued |
| 2 | Q1_0 gate/up the same way | six rows 24 x 30 us = 0.7 ms | 0.7 | experts | handed over |
| 3 | Copies and flags on rank 0: 0.74 ms per step in launches under 7 us (kfd_memcpy_u32 403 us, gtt_pub 332 us). Read the 2 KB task table from GTT or launch its copy without barrier beside the shared expert; fuse last copy and flag into one launch | 0.3 to 0.5 ms, all row counts | 0.6 | clstep | handed over |
| 4 | Rank 0 idle 1.6 ms per step between launches (host round trip per layer) | up to 1.1 ms, partly in 81e9bdae | 0.7 | clstep | in work there |
| 5 | Down reads the gate/up column parts itself: SwiGLU inside its table build, one launch fewer | 14 x 6 us = 0.08 ms | 0.5 | clunlock | later |
| 6 | q_b with activations in SGPRs | one row 0.33 ms | 0.5 | attn | handed over |
Refuted on paper:
- Move expert rows from rank 0 to ranks 1 and 2 (they wait 3.3 ms per step): the fullest card limits the resident set, 1/6 more rows there means about 1/6 fewer resident experts. RAM reads cost more than the 0.6 ms gained.
- Q5_K bit-plane tables: LDS floor about 120 us against 210 today for the attention set, before table builds.
Change numerics or quality, for the user only, not adopted: v_dot4 activations; top 5 instead of top 6 experts; dropping mHC streams.
From strata-ref (docs/release-notes, read 23:10; speeds are their claims, not checked here):
- Router prefers experts already on the card (they report +15 % decode on a 12 GB card): changes the chosen experts, so for the user only. Little to gain here: 90 % of the experts are resident and the measured steps at position 16 have no cold read.
- Layer-major prefill in large pieces: same direction as the tile engine of clprefill, nothing to hand over. Huge pages for the RAM copy of the experts (they report 651 to 694 tok/s prefill): only matters where RAM reads are on the critical path; note for clload and clprefill, not priced.
