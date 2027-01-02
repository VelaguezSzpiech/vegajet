# Session B second round — parent e82c1e99

**KEEP both — D verified T-A1/T-B1/T-A2, 8K Q8.** Compared against B-query only, not stock A or the integrated engine. `python3 -B ../work/width_pair.py T`, output T-pair.log. Each run matched all 1546 output IDs, all 3 best-value hashes and 6/6 recall. First answer M2/3/4 had 73/16/152 passes in each run, saving 259/528.5/929 us respectively. Next answer saved 278/571/971 us per M2/3/4 pass. Raw (399 passes) 9760/8839/9751 us, saving 916.5 us; first answer M4 18646/17705/18622 us. All changes beat each adjacent control. Committed tok/s including drafter and host: first 154.0/160.6/154.1, next 123.6/130.1/123.5, raw 101.6/111.7/101.6. Raw beat 252 us forecast which credited only discounted attention, not other restored forms; no isolated component attribution. M4 beat 756 us forecast but below simulated 1023 us. These are separate widths, not additive. Integrated and deep performance unmeasured by B.

B-05-rmp (4446b5bc, proof ab649096) + B-06-one (304b04fb, proof e45ed2e9). D candidate `B-both-01`, paired baseline **B-query-01**, manifests `$DEV_BULK/builds/hy41/s1227b/spb/`. No other B experimental patch. Reproduction and rollback notes in sprint-1227b/patches/B-05-rmp.md and B-06-one.md. Earlier CPU-only variants kept on hy41/s1227b-spb-offline-1434.

## Where M4 growth comes from

`python3 -B ../work/rank.py` from spb/src. Input `mri/1227`, unmodified baseline pre-B-01, card 0, first drafted answer. Values us/pass growth M4 minus M1, sum of individual stamped part means, **never across cards**. Column totals can differ from uninstrumented median differences. M1 and M4 have 609 and 817 launch entries but only 573 and 565 stamp groups respectively. M4 has six families with 48 sparse launches each. B-01 already replaced two of the six with a single batched family, and A owns another two.

| Part | 8K | 200K | Disposition |
|---|---:|---:|---|
| Sparse attention + gate |1491.8|1490.4|Largest remaining repeated launch. 12→48 lin_beside. B-05 returns to 12 with private regions. |
| Expert gate/up + down |2517.4|2545.5|Two different operations, each already 41 batched launches, no per-row copies. Growth from expert work, not dispatch. |
| Scan and merge |2149.5|3410.4|A's two families. |
| index_w and index_query stamps |1477.0|1429.4|B-01 removed dense + stripe_query. RMQ, store and pack already one per affected layer. |
| Window attention + gate |842.6|841.9|30 lin_beside → 30 rmc_win_k4, already batched. |
| Gather |283.6|264.5|12→48. Previous Q5 fan measured only in simulator: 58 us saved/pass best at full overlap, 23 us lost at 25% shared, no promotion. |
| Sites incl head |507.3|532.0|79 site4 mixing calls at both widths. More data, not a 4× launch count. No benefit proven from changing fences. |
| Other dense+router, attention products |1021.7|1016.2|Merged by width already. |
| Rest |−142.8|−143.7|Includes Engram collapse. |
| Stamped sum growth |10148.1|11386.7| |
| Plain median growth |10184.7|11474.7| 10.270→20.454 and 10.624→22.099 ms |

## Raw

Far dispatch was excluding every one-row specialization, not just changing sparse search. The 42 attention launches (12 sparse + 30 windows) revert to lin_beside, 41 FFN first+choice pairs stay separate, and four Engram closes and four mixings remain. B-06 uses the existing checked single-row forms again. Far detection now maps both lin_qk and lin_qk_t to the stage (positions 0..3, never the global position) while preserving the window ring. `one_age` fallback is unchanged. No new device kernel for M1, no claim of separate FFN or Engram time savings. B-05 is never selected at M1. Hence separate forecasts/proof thresholds, not a sum.

## Offline integration and initial device check

`git merge-tree --write-tree e45ed2e9 ae8843a5` → `2294d505439923d0ecf40a963b107f0392e6dd32`, no conflicts. `spb/work/integrated.sh` overlay + `stress.sh` reused D's paired-reader object, ran the CPU stand-in with direct4, B-query, RMP, FAR_ONE and reader way31/128 together. Bulk `spb/int/stress.log`: 53 Q5 cases 2047 through 1048576 incl direct/stripe cutoff and final tail, JUNK PASS, 1,344,912 launches and 5,790,834 address arguments, 0 outside. `spb/int/alltags.log`: VJ_HY41_PATCH_CHECK=2, all 65535 tags plus 2893 sampled positions per card/width; 49072 exact comparisons + 19356 expected alternate-form fallbacks, no mismatches. Stand-in does not prove arithmetic or speed. `spb/work/rmp-real-sim.log` additionally compares all six M/head shapes with real gate weights and randomized disjoint synthetic KV histories: compiled gfx906 simulation compares every output byte exactly.

D B-both-01 exact 8K (job 0169ec8999a24cc08292f3359b169272): all 1546 IDs and three best-logit hashes equal to A, 6/6 recall. Not a performance run.
