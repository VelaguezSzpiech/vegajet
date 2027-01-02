# TRIALS lane astra

## Round 8 — 02:52

v2 calibration trace8 1334.906 (−4.62%), v53 −12.861 vs −13 MEASURED. 11 exact trials (role8.log, CLIMB.tsv), all v2 ties. DROP +role6, +downsl384: raw simulation 1305.862 → 1376.518 / 1313.985, forecast −20.5 on role6 missed. No card claims. IQ4_XS first build spilled (12 B), nonoverlap 27 VGPR clean. All gates, ABI, map, w5 syntax passed (heavy.sh after light.sh terminated). 42 baseline timelines: 245-cycle same-word queue cuts median absolute residual on down 1.187 → 0.545 us but mispredicts by format; GU unchanged 0.455. Not a correction to v2.

## Round 7 — d6476e8ccf61 restart, down lookahead

9 down modules, 768 groups, 29–32 VGPR, no spill, gates + 123 address lists PASS. ISA first-barrier weight requests, depths 1/2/3/4: 23 = 7/11/15/19, 21 = 6/9/12/15, 18 = 4/7/10/13. Total loads unchanged. ESTIMATE 20.5 us, below standalone card gate; CPU only. Order tests stopped at 02:25 before down ring scoring. d6476e8ccf61 calibration 1336.582 vs 1399.50 (4.50% low); all 15 keepers and three handoffs retested, bits and ranks unchanged. 10 more GU trials equal; best scratch x 1301.905 → 1300.129, two-record 1345–1346, none promoted. MEASURED climb22 v53 −13 vs simulated −29 exact, in new base. Score v1 retired per INBOX. See STRUCTURE7.md.

## Round 6 — GU, 01:58

11 additional equal scores including three GU-only controls. Best SIMULATED 1307.545 → 1301.905; early routing weight pays on 21 only, pipeline + burst pays on 18. FULL GU only 1334.906 → 1305.862, v53 refinement handed over. Logs g53-1.log, gu-hand53.log. Scale early on 23 +1.29 slower. Follow race6b.log for alternate scratch layouts.

## Round 5 — GU, 01:46

10 additional equal scores including two GU-only controls. SIMULATED g2 1352.655 slower. Delaying table publication to overlap first reads + burst arguments on selected formats brought expert score 1336.582 → 1307.545 with previous down mix. GU alone FULL=1 1334.906 → 1318.661 (v51) → 1311.503 (v52 replaces v51). Both handed over, no card claim. Logs gu5.log, gu-hand{51,52}.log, g{51,52}-1.log. Continuing race5.log.

## Round 4 — CLIMB, 01:35

`CLIMB.tsv` 13 completed scores incl control, all equal. SIMULATED fixed-rank max 1336.582 → 1330.949 us with 768_la/768_l/768_s for down 18/21/23. No 15 us handoff. Calibration: raw 1317.59, cycles normalized to trace8 observed clocks 1336.58 vs 1399.50 (−4.50%). Heavy slots occupied, ran one variant at a time through sim.sh; cache avoids repeating completed launches across pauses. GU sharing and same-grid prologue controls built, static tests PASS, scoring in progress (serial4.log then serial5.log).

## Round 3 — expert down (astra-down-pair) and CLIMB scorer

MEASURED next1 baseline 6859. DERIVED trace8 less 1.5 us per launch, full expert block 1381.94 / 1399.50 / 1382.64; down 548.42 / 557.37 / 547.43. dram=520, no added charge. Original ESTIMATE 102.1 us before factor (57.5/26.4/18.2 by IQ4_XS/IQ3_S/IQ3_XXS), targeting the 768 arrival atomics, 32 partials per tile and table duplication.

- SIMULATED `down.log` screening, real weights at real addresses on rank 0 layers 30/14/4, generated inputs: 768 groups → 192 paired or 96 quadrupled, same 1536 waves. All outputs bit-equal; weighted down 487.89 → 522.47 / 530.21 us SLOWER. Reduced L2 bytes but later median completion and slower tail, particularly at 96 groups where the 90th percentile IQ4_XS ends at 11.30 vs 9.52. Never count fewer atomics alone as a gain.
- `winner.py base 192 96`, `winner.log` SIMULATED: simulator assigns atomic winners in functional execution order rather than simulated issue order. For base 23/21/18, 17/16/17 of 24 winners issue before the last contributor, 7/2/7 start loads before all increments issue. Shifting winner finish by missing time would explain 0.218/0.068/0.022 us a launch, 5.916 us a step vs ~60 missing (`residual.log`), not the full gap. This is a timing limitation, not evidence that the hardware reads early.
- `map.log`: address spans for 123 actual lists, exact operation tree for all group sizes. 12-strip placement reduces modeled number of distinct qa quarters over the 20 scalar cache domains 960→320. Winner-only acquire moves buffer_wbinvl1_vol behind winner branch. Separate exchange storage removes one LDS barrier; early-qa arms schedule scalar loads before weights. 33 modules across 11 variants compiled, 0 spill, HSACO gate / hazard / FP instruction / barrier / DS-offset checks passed, gate4.log and bar4.log. Canceled earlier unscored down2.py-style probe (`down.py` second invocation) during built-in card wait to run full scorer instead.
- `score.sh VARIANT`, `climb.py`: worst fixed rank all format pairs, weights 5/2/7/1/3/11/12; numbers in CLIMB.tsv only after successful bit and calibration tests.

## Round 2 — MIX exchange (astra-site), 12-26 00:37

MEASURED next1 6859 us/token after additional SPREAD targets. No performance handoff. SIMULATED 3d90b9a1ce3b, one thread, real weights, generated states, MIX module identical in eng17/18. Timing breakdown uses layer 14 actual addresses from draft2/trips/dump.txt; prefilled peer data, so only local timing evidence. Not timing PCIe. Raw hypothesis 50 us, threshold 40 after 0.6 × 79 means at least 0.844 us per site.

- `bash site.sh front: first:-DVJ_HY_FIRST 'shuffle:-DVJ_HY_FIRST -DVJ_HY_SHUFFLE'` with front.patch. Sender groups first and relay waves first did not materially reduce issue latency (`site1.log`, old memory model). Shuffle eliminated one scattered read but ds_bpermute_b32 offset:208 was simulated without its immediate, wrong transmitted words on all cards. Reject, also slower. New offset checker detects 3 offending instructions and none in eng17/eng18 (offset17.log, offset18.log).
- `QUICK='' bash site.sh 'explicit:-DVJ_HY_FIRST -DVJ_HY_SHUFFLE'` with explicit.patch. Force lane address into a register. site2.log PASS 42 launches, but rank 1 first sender 0.953 → 1.074 us at dram=520 fetch=0. Strengthened comparison (`sitebits.log`) against eng18 plus front/first: 96 launches PASS, real weights at 5 sites incl failure, denormals, cancellation, infinities and NaN.
- `bash site.sh firm:-DVJ_HY_FIRM` with firm.patch: publish independent cell sums before polling instead of in parallel with dependent sums afterwards. site3.log PASS 6 launches but 122 VGPR exceeds limit 115. dram=520 fetch=0 rank 1 first-poll-to-local-publish 1.554 → 1.555 us. Extra barrier and code, no gain. Drop.
- Final retest site4.log, SIMULATED dram=520 fetch=0 rank 1, baseline/front/first/explicit/firm first sender 0.953/0.958/0.992/1.074/0.953 us. Negative control (`negative.log`, `test4.log`): shuffle transmitted-line mismatch correctly exits 1. Regression suite `python3 -B ../src/tests/test_hy41_rank_audit.py` PASS 4 tests.
- `python3 -B relay.py ../../draft2/work/cards/trace8.log` (relay.log): DERIVED prior attention rank offsets to latest −0.19/−1.45/−2.60 us, prior expert half −0.64/−0.04/−0.55. ESTIMATE separately optimized asymmetric relays 28–35 us per step across trip assumptions 1.1–2.0 us before discount. Not worth a kernel. `s_inst_prefetch` not supported by llvm-mc for gfx906; no unsafe queue-order changes. Active code list `nx-attn` already covers attention and self; DERIVED self-tail: eng18 vj_hy41_split_last_t 20052 B (llvm-readelf -s) = 5 blocks, choice branch within first 2 blocks (last.isa). Expected 630–633 waves / 15 selected × 3 blocks × 4096 B × 41 = 21.2 MB logical traffic avoided, equivalent to 23.8 us at 890 GB/s if it were all in HBM, not a time bound. Repeats and overlap expected, below threshold; not built.

## Round 1 — 12-26 00:26, split_last (astra-cells)

MEASURED tail2 entry 4 6887.9 us/token. DERIVED trace8 net ffn_in 659 us; stamped slowest fixed rank 733. Scope below: SIMULATED 3d90b9a1ce3b, layer 14 real weights plus generated input and peer data, old real launch-list dump, fetch=100, DRAM=560/450. Max of three ranks. No card claims.

- cells.log, `bash run.sh 21 33 32 22` with cells.patch. Router/down groups per 8 rows 2/1 → 3/3, 3/2, 2/2. Worst sender 7.49 → 10.79, 10.27, 8.43 us. More waves and repeated activation reads; full split 362 groups against 360 modeled slots. All checked output bytes equal. Drop.
- direct.log / delayed.log, direct.patch, `FLAGS=-DVJ_HY_DIRECT=3 bash run.sh 21d`, then `bash delayed.sh`. Process probabilities in incoming cell order without transpose, compact by 16 subgroup maxima. 153/153 standalone checks including ties and lost cells matched, full layer outputs matched. Delayed choice (195 artificial loop iterations): 14.882/14.955 → 14.445/14.484 us. ESTIMATE 10.75 us/token after 0.6 × 41, versus 51 forecast, below 40. Compiler did not unroll ranking loop.
- side.log, side.patch, `FLAGS='-DVJ_HY_DIRECT=1 -DVJ_HY_SIDE -DVJ_HY_SIM_LOOPS=142' bash run.sh 21sw`. Separate wave collects u during ranking after earlier router read. SIMULATED 16.479/16.376 us, slower despite shorter delay, 16 SGPR spills. Drop.
- late.log, late.patch, same flags with VJ_HY_LATE instead of VJ_HY_SIDE, 21lw. All waves collect after ranking before final barrier. SIMULATED 14.554/14.544, ESTIMATE 8 us/token. Macro redefinition warning; no shipping build. Delays proxy sender skew, not actual link timing. No host/gate work for rejected variants.
