# Session A — 2026-12-27 14:37 UTC

**Keep d3f541f5 + proof c4e4bdb3 (A-01/A-02) with VJ_HY41_DIRECT=4**. Integrated B timings must be tested separately. The installed base, prod and other branches are unchanged. Revert to base or disable the variable. All patches, tests and rollback notes under sprint-1227b/patches/A-*. Branch hy41/s1227b-spa, tip 38c8bc01 includes unpromoted experiments: do not merge wholesale.

MEASURED by D, plain 8K needle, A/B/A S-A1 S-B2 S-A2, 1546 output IDs + all three best logit hashes equal, 6/6 recall. The earlier S-B1 telemetry stop on missing VmSwap is excluded. `python3 -B spa/work/paired.py` checks the three successful runners, pass counts, and hashes. Times in us for the complete pass, not stamped groups or sums of cards.

| case | passes per run | A1 | direct | A2 | mean A minus direct |
|---|---:|---:|---:|---:|---:|
| first width 1 |42|10238|9928|10243|312.5|
| first width 2 |73|13651|12996|13661|660|
| first width 3 |16|17219|16174|17217|1044|
| first width 4 |152|20417|19047|20432|1377.5|
| reuse width 4 |51|20348|18986|20368|1372|
| raw |399|10222|9927|10231|299.5|

DERIVED: -6.74% verify4, -2.93% raw. The 938 us verify4 forecast allowed extra 301 us for peer writes and overlap; the simulated isolated change of 1239 us was closer, still 139 us below the observed pass difference. Not assigning that residual to any one cause. Native vs direct per scan 64/54 VGPR, 79/32 SGPR, 46660/22864 B LDS, 22464/6696 B text, 0 spills and scratch. All six pre-existing function text sections byte-identical to installed. 240 waves per launch, M4 48 ->12 launches/card. Pos8191 card2 M4 union 684 keys = 350208 global key bytes/layer, paired 1367 = 699904, vs native at least 2732*144 + 4*511*512 = 1439936 even before padding and repeat reads. These are source traffic counts, not measured HBM bandwidth; no query or output traffic included. See A-01-direct.md for ordering, partitions and replay.

Other work: A-03 (61cc3e0a) optional raw cap if 24K regresses; simulated, not in paired test. A-04 (aa38edab) exact shared screen at >=655360, 0.459 ms simulated M4 saving at 980K, no device claim. A-05 (398ba277) offline real p2112 seeding/pruning exact, zero pruned, reject for this shape. A-06/A-07 (061bbe5f/38c8bc01) optional batched merge, 240 CPU cases, 39 VGPR, 16 waves at M4, ready in requests/A-merges.md for D only after higher-priority checks. No device approval without separate paired run. All three kernel options off by default. Launch replay at 1M is not actual deep decode. No compatible production deep dump or live run under D's per-job limit known.
