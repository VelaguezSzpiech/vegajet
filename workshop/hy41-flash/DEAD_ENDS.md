# Hy4.1 Flash: dead ends and deferred ideas

Older closed levers: HANDOFF.md ("Closed levers"), RAW-RACE.md, LEARNED.tsv.

## Sprint 2026-12-27 b (details: sprint-1227b/LEDGER.tsv, spa|spb|spc/work/RESULTS.md)

Refuted or not worth it
- Hierarchical pruning / previous-winner seeding of the sparse search: exact on the real p2112 dump, but even ideal unseeded boxes pruned 0 of 168 bounds (A-05). No evidence at depth.
- Q5 deduplication of identical KV reads across verify rows: byte-exact, simulated 58 us a pass at full overlap, loses 23 us at 25 % shared (B). Off.
- Adaptive draft width / other --spec-conf: held-out CPU replay gains small, 0.80 won all four profiles (B). Keep 0.80.
- Transposed index store, unroll 16: simulated -74 us but 56 VGPR, 4 waves, fails the gate (B).
- Reusable dispatch prefix: at most 3 us (B).
- 256 paired reader rows: needs about 325 MiB a card against 185 at 128, over the memory limit (C).

Built and CPU-exact, not measured in a paired card run (not in any build)
- Batched far_merge (A-06/07, forecast 386 us per 4-row pass at 8K).
- Exact shared deep INT8 screen for 655K and beyond (A-04, simulated 459 us at 980K); no way to test deep decode inside a 180 s card run.
- Raw scan cap (A-03); coalesced reader IDs and scale prefetch (C-02/03, exact on cards only); pick pipelining (C-07).
- Prefix checkpoints in RAM (D, opt-in, off).

Method notes
- The MRI's 177 ms reading batch is sampled after a 1.5 s rest with the heat breaks skipped; do not use it as sustained speed.
- A card.sh test run (180 s) cannot read 64K; deep checks of a new build need the certification through `card.sh live` from prod/live.
