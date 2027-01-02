# HANDOVER decode3, 2026-12-25 19:16: vj_hy41_rmq v2.3b (`@rmq`) DONE (-30.6% L30 / -28.2% L1 at k=4) -> starting `out` (q8s16/q8s8)
- Branch `hy41/decode3-rows`, commit `42771e56` (on top of `5afc048a` `rmc v15.2`; `v14.2` is in card base per `18:47` entry).
- Frozen module: `/srv/dev-bulk/builds/hy41/decode3/qk_out/mod-rmq-v23/vj_hy41_rmq.hsaco` (`9442a26f465f9e9cc62597f904ca8f98ab4a559aaeb533c1c67ceb0275602c4e`, `34720 B`, `SHA256SUMS` in same dir).
- Hook: `@rmq` beside `@rmc`/`@share` (`RowsOpts::rmq`, `rows_rmq`, `rows_unshare`, `rows_has_one`, `rmq_fits`, `rmq_groups`). Replaces `vj_hy41_rm_qk` for `k = 2, 3, 4` (`BITS EQUAL` to `k` one-row `vj_hy41_lin_qk` and `vj_hy41_rm_qk`, byte-for-byte one-row round-trip).
- `SIM_PAR` finding on old `vj_hy41_rm_qk` (`k=4`, `work/qk_out/sens.log`): `level 2 x10` `-15.4%` L30 / `-15.3%` L1 (`l2_b = 34.31 MB` = `3.81x` HBM traffic because all `k` rows re-read and re-unpacked `q_b` + `k_b`), `arith half` `-9.3%` / `-12.4%`.
- Design (`vj_hy41_rmq_k{2,3,4}`): merges all `K` rows per `(h, t)` so `q_b` + `k_b` are read/unpacked once (`l2_b`: `34.31 -> 9.66 MB` L30, `17.23 -> 4.59 MB` L1), broadcasts `q_lds` via `float2` `ds_read_b64` + `dot1k<K,B>` (removes `256` `v_readlane_b32`/wave), reduces 1 row per wave, and splits the `6` overflow `t < 3` pairs on L30 `k=4` (`3*nh = 66 > 60` CUs) into `12` `K=2` groups (`gx = 98`, capping max CU work at `6` row-equivalents).
- SIMULATED (`3d90b9a1ce3b`, `dry=False`, `work/qk_out/rmq_v23_bits.log`, old `vj_hy41_rm_qk` -> new `vj_hy41_rmq_k{2,3,4}`, `us`):
  - `L30_win (nh=22)`: k=2 `16.22 -> 14.34` (`-11.6%`), k=3 `19.91 -> 16.65` (`-16.4%`), k=4 **`24.41 -> 16.94`** (**`-30.6%`**)
  - `L1_sp (nh=11)`: k=2 `10.05 -> 9.84` (`-2.1%`), k=3 `11.82 -> 10.67` (`-9.7%`), k=4 **`15.64 -> 11.22`** (**`-28.2%`**); `L1_sp_p1021` k=4 **`15.64 -> 11.22`** (**`-28.2%`**)
  - 42-layer pass (`30 L30 + 12 L1`, DERIVED from SIMULATED): k=4 **`920.0 -> 642.8 us` (`-30.1%`, `-277.2 us/pass`)**, k=3 `739.1 -> 627.5 us` (`-15.1%`), k=2 `607.2 -> 548.3 us` (`-9.7%`). Card ESTIMATE at k=4: `1082 -> ~756 us/pass` (`-326 us/pass`, `-277 us` if cards gain only simulated us).
- Gates & proofs: `vj_strict_gate.py --max-vgpr 40` 3/3 PASS (`28/30/34` VGPR, `94/80/100` SGPR, `4608/6912/9216` LDS, `0` spill, `6636/8156/14112 B` text, `0` flat/mul32/bfe64), `hy41_fp_check.py` 3/3 PASS vs `vj_hy41_lin_qk`, `test_hy41_rows_step` PASS (`+gu64` and non-`gu64`, `1134` rmq launches, `0` bad, negative checks PASS), `hy41_engine.cpp` C++20 compile OK. Handed over in `draft2/work/INBOX.md`.
- Next: Target 2 — `out` (`vj_hy41_rows_q8s16_k4` / `vj_hy41_rows_q8s8_k4`, `1116 us/pass` MEASURED). `SIM_PAR` already completed (`sens.log`): simultaneously VALU+DRAM+latency bound on `48/60` CUs (`12` CUs idle) with `6 vs 5` wave imbalance and `DEEP=false`.

# HANDOVER decode3, 2026-12-25 18:36: vj_hy41_rmc v15.2 FINAL (core stopped per 18:35 order) -> starting rm_qk + out (q8s16/q8s8)
- Branch `hy41/decode3-rows`, final core commit `5afc048a` (builds on `c1a389cf` v12.0, `298bcee9` v13.3, `b2a6e9ee` v14.2).
- Frozen module: `/srv/dev-bulk/builds/hy41/decode3/rmc/mod-v152/vj_hy41_rmc.hsaco` (`fd08c6bcf03ad5e76108816d12c1bba529fdeff3ec1737a592262d56981511b4`, 107672 B, `SHA256SUMS` in same dir).
- Strict gate (`--max-vgpr 40`): ALL 6 PASS (`40` VGPR, `<=100` SGPR, `0` spill, `<=17668 B` text, `0` flat/mul32/bfe64). `hy41_fp_check.py`: 6/6 PASS vs `vj_hy41_lin_beside`.
- `BITS EQUAL` (sim `3d90b9a1ce3b`, check ON): ALL 9/9 cases (`30/14, 1/14, 30/200, 1/200, 30/500, 1/500, 30/1200, 1/1200, 1/1021`), `k=1..4` (`36/36`, `0` bad, `work/rmc/v152-bits-*.log`). `test_hy41_rows_step` PASS (`+gu64` and non-`gu64`, 978 `@rmc` launches, `0` bad); `tools/hy41_engine.cpp` C++20 compiles cleanly.
- SIMULATED (`3d90b9a1ce3b`, `NOCHECK=1`, `us`, `RMK -> v6.2 -> v14.2 -> v15.2`):
  - L30 P200 k=2/3/4: `33.27/40.53/50.73 -> 29.95/36.55/34.97 -> 26.38/28.91/31.86 -> 26.19/28.85/31.89` (k=4 **62.9%**)
  - L30 P500 k=2/3/4: `50.05/55.83/70.99 -> 48.46/50.43/56.40 -> 30.25/42.68/48.75 -> 30.63/43.12/46.44` (k=4 **65.4%**)
  - L30 P1200 k=2/3/4: `49.62/52.27/69.95 -> 49.45/51.85/57.93 -> 31.41/44.41/50.44 -> 31.78/44.31/47.14` (k=4 **67.4%**)
  - L1 P200 k=2/3/4: `17.64/22.88/33.74 -> 19.70/23.88/27.94 -> 17.13/20.07/23.96 -> 17.13/20.42/20.04` (k=4 **59.4%**)
  - L1 P500 k=2/3/4: `35.12/36.25/44.87 -> 29.16/36.39/35.64 -> 22.34/24.95/27.58 -> 22.79/25.00/27.63` (k=4 **61.6%**)
  - L1 P1200 k=2/3/4: `34.00/47.35/60.32 -> 33.76/42.92/46.81 -> 29.63/35.87/38.59 -> 29.63/35.87/38.50` (k=4 **63.8%**)
  - Weighted 42-layer pass at k=4 (`30` sparse + `12` window, DERIVED from SIMULATED): P200 `1621 -> 984 us` (60.7%), P500 `2198 -> 1386 us` (63.1%), P1200 `2649 -> 1721 us` (65.0%).
- MEASURED on cards (coordinator `18:35`, `rmc1.log`): v6.2 saved `0.86..0.93 ms/pass` at `k=4`, while `k=2,3` were `0.31..0.40 / 0.14 ms` slower; v14.2 running in `pair1`. Handed over `v15.2` to `draft2/work/INBOX.md` (with note that `rows_rmc` can be restricted to `k==4` in 1 line if `pair1` confirms `k=2,3` card loss).
- Core work STOPPED per `18:35` order. Next: `SIM_PAR` sensitivity + >=25% speedup at `k=4` on `vj_hy41_rm_qk` (`1082 us/pass` MEASURED) and `out` = `vj_hy41_rows_q8s16_k4` / `q8s8_k4` (`1116 us/pass` MEASURED).

# HANDOVER decode3, 2026-12-25 17:16: vj_hy41_rmc v6.2 frozen + @rmc engine hook DONE and handed over to draft2/work/INBOX.md
- Branch `hy41/decode3-rows` (merged `514c9c4a` `@onelist`): commits `3844659a` (`vj_hy41_rmc` v6.2 kernel) + `8326fecc` (`@rmc` engine hook beside `@share`).
- Frozen module: `/srv/dev-bulk/builds/hy41/decode3/rmc/mod-v62/vj_hy41_rmc.hsaco` (`e9c81b13bd600f301c9ba74e08ea818f3aa52d38cf6e7830d755b7f978783e2a`, 97928 B, `SHA256SUMS` in same dir).
- Strict gate (`--max-vgpr 40`): all 6 PASS (`sp_k{2,3,4}` 39 VGPR / 18432 B LDS; `win_k{2,3,4}` 40 VGPR / 20480 B LDS; 0 spill, 0 flat/mul32/bfe64, <=20300 B text). `hy41_fp_check.py`: 6/6 PASS vs `vj_hy41_lin_beside`.
- `BITS EQUAL` (sim `3d90b9a1ce3b`, `tools/hy41_rm_probe.cpp`, check ON): all 5 cases `30/14, 1/14, 30/1200, 1/1200, 1/1021`, `k=1..4` PASS, 0 warnings (`work/rmc/v62-bits-*.log`).
- SIMULATED (sim `3d90b9a1ce3b`, `NOCHECK=1`, old `vj_hy41_rmk_core_k4` -> new `vj_hy41_rmc_{sp,win}_k4` v6.2, `us`): L30 P200 `50.73 -> 34.97` (68.9%), P500 `70.99 -> 56.40` (79.4%), P1200 `69.95 -> 57.93` (82.8%); L1 P200 `33.74 -> 27.94` (82.8%), P500 `44.87 -> 35.64` (79.4%), P1200 `60.32 -> 46.81` (77.6%). Window k=3 `40.53/55.83/52.27 -> 36.55/50.43/51.85`; window k=2 `33.27/50.05/49.62 -> 29.95/48.46/49.45`.
- `@rmc` hook (`core/hy41_rows_step.hpp`): upgrades `vj_hy41_rm_core` before `@share` for `k=4` (sparse + window) and `k=2,3` (window only); `rows_unshare`/`rows_has_one` restore exact one-row `vj_hy41_lin_beside`. `test_hy41_rows_step` PASS (`+gu64` and non-`gu64`, 894 rmc launches, 0 bad, negative checks PASS); `tools/hy41_engine.cpp` compiles cleanly.
- Next: iterate beyond v6.2 toward the 60% target (attack `d=8` RoPE 8-burst stall, `core_finish` 4-deep prefetch, `H=4` 2-heads/wave to eliminate wave-2 spillover, single-read `gate_w`).

# HANDOVER decode3, 2026-12-25 15:10: k=2..4 merged Engram, layer 0 FFN, inputs, head/argmax (@few + rows_dense) DONE and handed over to draft2/work/INBOX.md
- Branch `hy41/decode3-rows`, commit `5a458c45` (WIP `b49a0c9a` + finalized hardening/gates/engine `@few` hook `5a458c45`). Built modules: `/srv/dev-bulk/builds/hy41/decode3/rk/mod/vj_hy41_rk_{step,site,engram,head}_m.hsaco` (`SHA256SUMS`), engine+replay: `/srv/dev-bulk/builds/hy41/decode3/rk-eng/`. Pass launches at k=4 (`+gu64`, `@many@attn@rsplit@exp@few`): 659 -> 566 (0 single-row launches left).
- Part 1 (Engram kv + dense down, existing `rows_q8s8_k2..k4`, 28..32 VGPR, 0 spill): SIMULATED (3d90b9a1ce3b, `dry=False`) BITS EQUAL k=2..4; k=4 `engram kv` (x4) `115.55 -> 30.52 us`, `dense down` (x1) `76.47 -> 22.90 us` = **-393.69 us/pass SIMULATED** (`work/rk/bits-q8s.log`).
- Part 2 (head screen/pick, argmax, site head, inputs, begin; `@few`, 4..46 VGPR, 0 spill, own `thr` per row enforced): SIMULATED BITS EQUAL k=2..4; k=4 `screen` `572.37 -> 145.23`, `pick` `49.03 -> 21.56`, `argmax` `75.01 -> 18.80`, `site_head` `62.95 -> 15.29`, `copy` `9.11 -> 2.30`, `begin` `9.00 -> 2.37 us` = **-571.92 us/pass SIMULATED** (`bits-head.log`, `bits-pick.log`, `bits-rk.log`, `bits-copy.log`).
- Part 3 (Engram rows/gather, close, non-site4 sites; `@few`, 31..46 VGPR except `vj_hy41_rk_site` 64 VGPR `tiled` same as one-row `vj_hy41_site`, 0 spill): SIMULATED BITS EQUAL k=2..4; k=4 `engram_rows` (x4) `20.76 -> 4.83`, `engram` (x4) `73.77 -> 18.58`, `close` (x4) `77.30 -> 18.79`, `site` (x4) `50.51 -> 13.05`, `site_nopart` (x1) `45.16 -> 11.30 us` = **-702.22 us/pass SIMULATED** (`bits-rk.log`; peer-exchange time unmodelled).
- Part 4 (dense gate/up via existing `rows_q8s4_k2..k4`, 28..32 VGPR; layer 0 `act` via `vj_hy41_rk_act`, 10 VGPR, 0 spill): SIMULATED BITS EQUAL k=2..4; k=4 `dense gate+up` (x2) `75.73 -> 24.98`, `act` `9.68 -> 2.55 us` = **-108.63 us/pass SIMULATED** (`bits-q8s.log`, `bits-rk.log`).
- Total DERIVED from SIMULATED parts at k=4: `2411.80 -> 635.34 us` (**-1776.46 us/pass SIMULATED**). All checks PASS: `strict-gate.log`, `hsaco-gate.log`, `fp-check.log` (15/15), `test-rows.log` (467,424 words, 0 bad + negative checks), `replay-rk-127.log` (`rc=0`, 33,186 launches address check PASS, 412,848 stand-in launches, 0 kernarg mismatches, `VJ_HY41_EARLY_CHECK=1` PASS). No card runs (lane has no card time).

# HANDOVER decode3, 2026-12-25 14:15: engram2 PARKED (owner: drafted decode first, bar 0.30 ms). No jobs, no dumps left
- State: branch hy41/decode3, merged with synth 393e8ffc. Switches +engram2 (beside) and +engram2l (in line), need @lines, engram, q8s, site4. After the merge lists and order proof PASS and the engine builds (work/merged.log); the merged engine has NOT run on a card.
- MEASURED us saved per step (new, new2, 1199 given tokens): engram2 153, 130, 137; engram2l 128, 114, 117 (en2b, one load). en2a: engram2 83, 96. Claim of 210 refuted.
- Cause: launches without the barrier bit do not overlap on our queue (COMMON.md line 132, I overlooked it). Real overlap needs product + site and mix + site as ONE launch each: about 60 us more (ESTIMATE).
- Accuracy: five of six texts pass against synth's eight nudges; own (engram2 0.3719) still to be compared with synth's median (real29own). Not joined to synth.
- To resume: decide own, then JOIN; run line work/run_en2.sh (one 1200-token case less per load, else 82 C); trace reader work/en2_trace.py; build steps work/en2.sh, work/merged.sh.
- 2 to 4 rows: section "engram2 for k = 2 to 4 rows" below, also in draft2/work/INBOX.md.

# NOTES decode3
Angle: exchange, placement, what is still read whole. Nothing is built or run yet. No background jobs, no card job.

## 2026-12-25 11:50 ACCOUNT (paused by BUDGET.md, go on from here)
Base MEASURED (real26a): 7837.5 us per new token, 8293 at 1200 tokens. With GuS64 MEASURED (real26b): 7537.6 and 8022 (separate load).
Where the step goes: blocks/real24-8.txt (stamped sum 8047, bare 7834, one change older than the base; +lin took about 260 off the small attention products).
| step | us | label |
|---|---|---|
| base | 7837 | MEASURED |
| GuS64 (balance, synth merges) | -300 | MEASURED, separate loads; NOT accepted yet, synth looks for the cause of its result (BUDGET.md) |
| 1. Engram layers 1, 11, 21, 31 rebuilt (mine, first) | -263 | ESTIMATE, no simulation yet |
| 2. routed_up: a third of the columns per card, sum of the experts exchanged first | -155 | ESTIMATE |
| 3. q_a + kv_a in thirds (split, part A) | -50 to -135 | split's ESTIMATE |
| 4. expert down in 64-row tiles (balance) | about -180 | ESTIMATE, gap is 362 |
| 5. sites: own values prepared AND cells sent early, both together | -90 to -300 | ESTIMATE, weak |
| 6. new tokens wait for the rows of layer 1 (synth way A) | about -80 | synth's DERIVED 72 to 99 |
| sum | about 6400 to 6700 | ESTIMATE |
4000 us is NOT reached by this design, and I know no proven way there. Floor 4029 falls to about 3650 (DERIVED: Engram -78, routed_up -137, q_a + kv_a -166).
4000 would leave 350 us for all launches, exchanges and tails; 604 launches alone are 966 us today. The missing 2400 to 2700 us are open.

## FINDING: the four Engram layers cost 418 us extra-heavy work, nobody has it as one block
MEASURED (real24trace, us per layer): close 19.4, rows 8.7, kv 33.4, engram 18.6, site_attn 24.7 = 104.8; times 4 = 419. A normal attention site is 12.1.
Causes: engram_kv (15360 x 1536 Q8, 25 MB) is read WHOLE on every card (floor 29.1 us, a third is 9.7); close and engram are single groups, one after the other; the site there is not in the four-part form.
kv depends only on the table rows, not on the streams: for layers 11, 21, 31 it can run long before, its exchange hidden. Only layer 1 is on the critical path.
### Design (arm name proposal: engram2)
- rows2: normed rows, one read per thread (today 96 each). Rows come from HOST memory under @ahead, so product groups must not read them there. Later: host writes them into card memory.
- P1: product, card owns a range of columns j of 0..1023 and computes rows 1024 m + j, m = 0..14. Then ONE 64-byte line (15 values + check) holds all of column j, and the reader needs exactly one line per lane.
  Shares uneven, card 1 (x8 slot) less, e.g. 392/240/392. No loader change: the whole matrix is on every card already. Send only after the last load.
- P2: takes the lines, writes s' = v*gamma, K' = k*gate, t' = s'*scale and per-group sums that need only rows and weights (60 of them: kk 4, vv, F = fn.s' 32, H = fn.t' 8, SS, ST 4, TT 10). No meeting of groups.
- one site launch instead of close + engram + site: all scalars from ONE meeting, 59 sums: today's 32 + <x,K'> 4, <yg,K'> 4, <x,s'> 4, <yg,s'> 1, <x,t'> symmetrised 10, <yg,t'> 4. Then x'' = x + post*yg + s*(g + scale) and cur directly.
- Local memory of the site about 61.5 of 64 KiB (DERIVED): tight.
- Price per layer (ESTIMATE): rows2 4.5 (one launch for 11, 21, 31), P1 14.6, P2 7, site 15. Step: 9 + 58 + 28 + 60 = 155 instead of 419.
- Rounding changes in the last bits: nudge rule. New exchange: first card run needs the coordinator's review of files and run line.
- Engine: @ahead cuts the list at the launches named "engram rows" (five parts); rows2 for 11, 21, 31 at about layer 7 needs those cuts moved. Their rows were there 978 us after layer 0 (real26a, few steps, worst 998).
- Boxes exist: kEngramAt, one per module. Every wait needs its limit and status word.
- Refuted if the simulator gives under 200 us for the four layers together.
NEXT: read q8_abi, hy41_launch_cache (tag patching), hy41_card_inputs, hy41_lin_step, hy41_synth_guard; write the kernels; simulate base and new with a version from VERSIONS; proof.json; commit; run line to the coordinator.

## Checked and put aside (DERIVED or ESTIMATE, none built)
- Row-owned MoE output (z and expert sum exchanged, y in thirds): about 3 us a layer better than item 2, but every group must read uncached lines; after item 2.
- q_a on the own partial before the exchange (five right-hand sides): about 4 us a layer at best, extra rows cost more than that.
- Early sends or prepared own values ALONE: both lost before (+forward, +prefold), DERIVED reason: the other path then decides the site.
- Whole experts on one card: about 8 of 16 on the busiest card against 5.3.
- routed_up is also in split's plan (part C, after part A): tell split before starting it.

## 12-25 13:35 engram2, form "beside": CPU step done, engine built 13:36
- Guard hole closed: site_engram may not lose its barrier (it needs the mix). Lists PASS: 5,171,100 launches, 3 arms, 250 damaged refused.
- New proof of order (tests/test_hy41_engram2_wait.cpp, en2-wait.log): three steps, three cards, tags wrapping: no circle, no box refilled before its reader ended. 9 launches per card and step beside another.
- Extra arm +engram2l: same kernels, nothing beside a site. Difference of the arms = worth of the overlap (pq2 ov1 warned: big sends beside big products did not overlap).
- Expected (step_us, DERIVED from simulator + ESTIMATE for the neighbours): base 7837.5, engram2l about 7695, engram2 about 7627.
- Run: decode3/work/run_en2.sh en2a. Waits for the coordinator's review.

## 12-25 13:50 engram2 for k = 2 to 4 rows (verify step). Design only, nothing built
- Boxes: kEn2Step is 218,496 bytes, today's cell layout (5120 per row) holds 2 rows, not 4. Send only the owner's columns: at most 6 x 64 x 5 = 1920 cells = 30,720 bytes per row, 4 rows 122,880: FITS, no new memory. Row r at r x 1920 cells.
- Product: weights once, k inputs. 1 row: 13.5 us, memory 73 % busy, arithmetic 23 % (SIMULATED); so 4 rows about 15 to 18 us (ESTIMATE) instead of 54 as four launches. Local memory 6 KiB per row.
- Mix: 8 groups per row, 31.2 KiB; beside site4_send64 (32.5 KiB) both fit in one unit (64,512 of 65,536 bytes). Weight reads (gate, scale, fn, bias) are per group and stay k-fold at first; they are small.
- site_engram: 48.1 KiB, one group per unit: 12 groups per row, 48 of 60 units at k = 4: fits, but nothing else with its size may run beside it, k = 5 does not fit.
- Sync cells: kEn2SyncBytes per row; mix buffer per row; own box per row.
- Order proof (test_engram2_wait) must run again with row boxes: writer and reader ranges are per row.
- draft2 builds the pass as k copies of the plain list with own row buffers: engram2 fits as copies as soon as the boxes are per row; the joined product comes second.

## 12-25 13:46 en2a: beside form REFUTED as claimed (89 us MEASURED, forecast 210, limit 110). Stopped by the heat guard, engram2l not measured
- MEASURED token to token, new tokens, new / new2: base 7793.3 / 7799.0, engram2 7710.4 / 7702.9: -83 / -96. Given tokens (rows are there early): 7615.9 / 7623.0 -> 7482.7 / 7493.2: -133 / -130.
- MEASURED card idle before layer 1, new tokens: base 44 us, engram2 80 / 70. Cause (DERIVED): base runs the close of layer 0 first and the rows launch after it; engram2 takes the rows first, so nothing hides that wait any more. About 30 us. @ram (synth) should give it back.
- Scalar loads are NOT the cause (DERIVED): en_kv asks 288 lines a group, 30 groups, 8640 lines in 13.5 us = 0.37 lines a cycle for the whole card, the card manages 1.5 to 2.4.
- About 80 us remain unexplained; en2b (stamps) decides: site beside product or mix longer, or kernels slower than simulated.
- Accuracy, ONE nudge per text (en2a-maxdiff.log), largest logit difference engram2 / nudge: en 1.00, de 1.00, code 194 (1.646 against 0.0085), tool 0.99, zero 1.41, own 0.74. No best token changed on 144 positions, texts of new and new2 equal. Code MISSES the limit of 3 with this one nudge; the rule asks for eight, to be fixed before a run.

## 12-25 13:50 ACCURACY of engram2, FIXED BEFORE THE EIGHT VALUES ARE KNOWN
- Limits come from synth's run with nudge=1..8 (synth/work/NOTES.md, 13:45:12): same base, same six texts, same 144 positions; the base is byte-equal between loads. No nudges of my own choice.
- Largest differences of engram2 (en2a, known now): en 0.4038, de 0.2402, code 1.6462, tool 0.7404, zero 0.4805, own 0.3719; no best token changed. Pass: every one <= 3 x synth's median for that text. One miss: engram2 stays out.
- Known before: only that nine OTHER nudges on code spread from 0.0043 to 1.65 (synth 12:05).

## 12-25 14:15 en2b: both forms measured in one load, all steps complete (rc=75 only from the heat guard in the last steps)
MEASURED us saved against base, token to token: | new | new2 (without the stamped steps) | 1199 given tokens |
- engram2 (beside): 152.9 | 129.9 | 136.9.   engram2l (line): 127.5 | 114.0 | 117.2.   en2a, engram2: 82.9 | 96.1.
- New tokens vary with the wait for the table rows (base idle 116 / 97 us here, 44 in en2a). My line of 13:46 "about 30 us lost because the close no longer hides the wait" is NOT confirmed: here engram2 idles less than base.
- WHERE THE 210 WENT (stamps, 20 steps, us per launch with about 1.6 of stamp): product 21.0 (SIMULATED 13.5), mix 12.7 (8.7), site_engram about 19.3 in line and 14 beside (12.9), rows 10.5 (5.2).
  Beside pairs: product + site 32.6 against 13.4 + 21.0 one after the other; mix + site 22 against 13.4 + 12.7; rows + ffn_out 22.8 against 12.9 + 10.5. So nothing overlaps (one stamp less explains 1.6 each).
  COMMON.md line 132 says exactly that: a launch without the barrier bit still starts after the end of the one before. I overlooked it; the 68 us of my forecast for the overlap had no basis.
- What is left of the beside form is 5 us less in site_engram per layer; cause not known.
- REAL overlap needs ONE launch: product groups + site groups in one kernel, mix groups + site groups in another. ESTIMATE from the stamps: about 12 + 9 us per layer for 11, 21, 31 = about 60 us per step.
- ACCURACY against synth's eight fixed nudges (slide/verdict5.log), engram2 / median: en 1.12, de 0.99, code 1.35, tool 0.98, zero 0.55, no best token changed: five of six PASS. own (0.3719) waits for synth's nudges 4 to 8. No verdict before that.

## 2026-12-25 21:25 — Race B One-Row Expert Down (`+gu64+downsl` / `+gu64+downsl384`, commit `383b7d0f`) HANDED OVER
- **Status**: COMMITTED (`383b7d0f` on `hy41/decode3-rows`, `git status` clean), FROZEN, VERIFIED, AND HANDED OVER in `draft2/work/INBOX.md` and `RAW-RACE.md`.
- **Root cause found (`SIM_PAR` + `SIM_TL` on `down_row1` and `split`'s `down_x64`)**:
  - `down_row1` (`655.8 us/step` SIMULATED) saturates `c.lds` (`6.5-8.5 us/CU`) and reads `k.a` (`32 KB` × 120 = `3.84 MB` L2); Ideas 1-3 (`down1_c2`, `down1_w64`, `down1_e4`) plateaued at `624.4 us/step`.
  - `split`'s 64-row-tile `down_x64` (`550.5 us/step` SIMULATED) was VALU-bound (`arith half` `-9.3/-21.0/-26.6%`) due to **136 `v_readlane_b32`/wave** (`209k` VALU) + `halves()` (`54k` VALU) + `s_waitcnt vmcnt(0)` before `s_barrier` (`0.38 us`) + 768 unpadded atomics hitting 2 cache lines (`k.sync[24]` = 96 B, likely reason `down64` got no gain on MI50 in `raw6`).
  - Ideas 4 (`down_x64_m` `M=2,3`) and 5 (`down_x64_2t`, `538.0 us/step`) proved we must keep `1536` waves (`6.4` waves/SIMD) and `<= 32` loads in `finish_tile` (`192 KB` `part`).
- **Winning design (Idea 6, commit `383b7d0f`)**:
  - `vj_hy41_gu_s64_sl_*` (6 kernels, `#ifdef VJ_GU_SL` in `ops/kernels/vj_hy41_gu_s64.hip`): pre-halves `act * wt[slot]` via 4 DPP ops right in the winner epilogue (128 waves) and writes `36,864 B` (`36 KB`, 64B-aligned quarters) `{xh[64], xr[64], restore[8]}` (`+8.7 us/step` SIMULATED across 41 layers).
  - `vj_hy41_down_sl_{23,21,18}` (`768x128`) and `vj_hy41_down_sl384_{23,21,18}` (`384x256`, 16 atomics/tile, 2x less `kTab` L2): loads `{xh, xr, restore}` directly into SGPRs via `s_load_dwordx16` (**0 `v_readlane_b32`**, **0 `halves()`**, **0 `k.a` VMEM loads**), pure `lgkmcnt(0)` `s_barrier`, single-burst kernarg load, and **64B-padded per-tile `k.sync` (`1536 B`)** to eliminate atomic cache-line contention on real MI50. Same `pack_down_x64_expert` weight layout (`pack_down_sl_expert`).
- **End-to-end verification (`decode3/work/down1/e2e_sl_bits.log`, SIMULATED `3d90b9a1ce3b`, `dry=False`)**:
  - **14/14 `BITS EQUAL`** across all 7 real model `(gf, uf -> df)` format pairs × `{768, 384}`: `diff = 0/1536`, `sync_nz = 0`, `nan = 0`.
  - **41-layer weighted (SIMULATED)**: `gu_s64` `804.0 -> 812.7 us (+8.7)`; `down` `655.8 (down_row1) / 550.5 (down_x64) -> 475.6 us (sl768) / 485.0 us (sl384)`. **NET combined (`gu + down`)**: `1354.5 -> 1288.3 us` (**`-66.2 us/step`** vs `gu64+down64`, **`-171.5 us/step`** vs `gu64+down_row1`!).
  - **Strict gate**: 12/12 PASS (`down_sl`: `31/30/30` VGPR, `68/65/65` SGPR, `0` spill; `down_sl384`: `28/29/26` VGPR, `69/66/64` SGPR, `0` spill; `gu_s64_sl`: `29-35` VGPR, `64-68` SGPR, `0` spill).
  - **Combined FP instruction set**: 7/7 pairs `extra=[]` (zero new FP rounding instructions).
  - **CPU unit test & engine syntax**: `test_hy41_down_sl` PASS (41 layers, negative span checks, packer), `test_hy41_rows_step.cpp` and `hy41_engine.cpp` C++20 syntax OK.
  - **Frozen modules**: `/srv/dev-bulk/builds/hy41/decode3/down1/mod-sl/` (`12` `.hsaco` + `SHA256SUMS`). Proof: `proofs/decode3-down-sl/proof.json` (`forecast_us = 7339`, ESTIMATE `-70 us/step`, `refuted_if < 40 us/step` on cards).

## 12-25 23:10 engram2 on base137 (new agent of this lane), branch hy41/decode3-en2, worktree /srv/dev-bulk/builds/hy41/decode3/w-en2, 794ce78d merged in. Hand-over folder decode3/hand-en2
- WHAT IS LEFT on this base, us a step. ESTIMATE (simulator, real list): Engram block 63.3 a layer today (close 6.4, rows 3.4, product 28.9, mixing 14.0, site 10.7) -> 34.0 = 117 a step, x 0.6 = 70. DERIVED from measured parts, in line: 91, with the new mix and site about 104 (the same sum gives 121 for the older base, MEASURED there 114 to 128). Beside @gate1 about 10 less in the forecast.
- NEW: vj_hy41_site_en_mix_t 8.65 -> 6.77 us, vj_hy41_site_engram_t 12.58 -> 10.28 (ops/kernels/vj_hy41_engram2_trips.hip), taken by @trips; without @trips the kernels of en2b run. Bits equal to en2b's kernels, 48 of 48.
- Beside: 16 to 26 us better than in line in en2b, cause not known (launches do not overlap). Not claimed; both forms are one switch: engram2 | engram2l.
- ACCURACY CLOSED: own 0.3719 / median 0.3744 = 0.99 (synth/work/slide/verdict6.log has nudges 4 to 8). All six PASS: 1.12 0.99 1.35 0.98 0.55 0.99, limit 3, no best token changed. The engram2 values come from en2a, that is before gu64; its dumps are gone, so one look on the merged build is needed.
- NO new waiting groups. Waits as in en2b: mix for product cells of a launch before it, site for the peers' lines and for the sums of its 8 groups; order proof tests/test_hy41_engram2_wait.cpp on @mix@query@last@trips PASS.
- @gate1 beside engram2 does nothing (its launch is gone) and is accepted. down1/gu_sl_v2 and down_sl_v5: given to lane plain, not touched.
- NOT tried, small: x . K and x . t of the site on the idle team (about 1 us of 10.3, probably hidden behind the link). Product: 13.5 simulated against about 19 without stamp MEASURED (en2b), cause open; that is the largest piece left, about 20 us a step.
- Tools: decode3/work/en2new: real.py (block, three cards, real addresses), pair.py (bits, lost cells), tl.py (stalls), lists.sh, engine.sh, packs.py (code lists).
- 23:3x lost cells / lines: 12 of 12 (lost.log), missing sums 2 of 2 (lost-sync.log). The simulator's clock stands still in an idle loop, so a limit never runs out there and it reports a deadlock: pair.py then reads the status word.
- Card memory at 776 GB/s: block 69.7 -> 37.0 = 131 us a step; the lower 117 counts, forecast stays 70.
- QUESTION of the coordinator (split the Engram product): engram2 IS that split, 6/4/6 of 16 of the columns, cells sent by the product launch and taken by the mix, no launch for the exchange. Product 132.6 -> about 76 us a step (DERIVED, en2b stamps less 1.9 each), floor 43.5.
- HANDED OVER, commit 4972a1c5, draft2/work/INBOX.md. Next: raw8 by the coordinator, then compare logits with the fixed medians.

## 12-26 00:45 engram3 (exact form of engram2), commit c52b85c0, branch hy41/decode3-en3, HANDED OVER, folder decode3/hand-en3
- WHY engram2 cannot be exact: it expands |x + y inv g post|^2, the gate dots and the site sums into 59 sums over other operands; each summand is rounded differently, no order of them gives today's bits. Exact needs three sums one after the other: |y|^2 -> closed streams -> gates -> mixed streams -> site.
- vj_hy41_site_engram_x: 16 waves meet three times, 11.6 us SIMULATED against 25.2 for close + parallel_g + site. vj_hy41_site is compiled with contraction: its fused operations are written out as fmaf.
- One layer SIMULATED: 57.5 -> 28.5 (dram 450: 64.0 -> 31.3). Base mixing is 8.2 with parallel_g, not 14.0 as in the old dump.
- Scalar spills: arguments read late through the kernarg pointer (LATE), 44 -> 0, and 0.3 us faster.
- Tools: tools/hy41_en3_real.cpp (weights, table rows), tools/hy41_en3_pair.py (bits, lost cells; NORMAL=1, not RANDOM: bash owns that name). decode3/work/en3: all.sh, lists.sh, engine.sh, packs.py.

## 12-26 01:55 engram3 for passes over 2 to 4 rows (@k4), branch hy41/decode3-en3k, worktree /srv/dev-bulk/builds/hy41/decode3/w-en3k, folder decode3/hand-en3k
- One Engram layer: rkt_close, rkt_engram_rows, rows_q8s8, rkt_engram, rk_site -> rkt_engram_rows, rows_q8s8s_kK (first 8 groups send this card's partials of all rows), site_engram_rows_x (8 groups a row). SIMULATED 60.8 / 61.1 / 61.5 -> 46.0 / 46.6 / 47.2 us for 2 / 3 / 4 rows.
- FORECAST 80 us a round code, 77 English; 0.6 x simulated alone is only 46 / 41. The rest is the link wait of today's close (32 KB a row over x8, DERIVED 9.6 / 14.4 / 19.1 us + trip), which the simulator does not see. MEASURED close 34 to 37.5 at 4 rows against 6.6 simulated.
- WHY the product is not split: card 1 is on the x8 link (6.85 GB/s MEASURED); cells for 4 rows need 26 to 32 us there plus 15.5 us of partial lines, against 32 us for the whole product (DERIVED).
- NEXT, not built: card 1 computes 10 to 12 of 16 units for itself and sends no product, about 20 us a round (ESTIMATE). One-row step: send the partials at the start of vj_hy41_site_en_kv, about 15 us a step (DERIVED).
- CPU replay (replay.sh) runs no kernels: its EXACT lines prove nothing about bits, only lists and addresses.
- Tools in decode3/work/en3k: all.sh (bits, lost), wait.sh, engine.sh, packs.py, hand.sh, replay.sh, en3k-run.sh (for the coordinator).
- 02:16 HANDED OVER, commit 0063c7a1, engine from e60324d9. Bits real 72/72, normal 72/72, 776 GB/s 18/18, lost 270/270.

## 12-26 early sends: LIST of waits on card 1's x8 link, base 538d343b, worktree decode3/w-early (hy41/decode3-early, no change yet). Nothing above 50 us
- CORRECTION of my "15 us a step": only layer 1. In the measured arm the products of layers 11, 21, 31 run beside the attention site of the layer before, before their site's partials exist (checked in dump-en3). Left: 3.9 us a step (DERIVED).
- CORRECTION of my "20 us a round" for card 1 with units of its own: best split 9 / 11 / 13 of 16 units for 2 / 3 / 4 rows, 12.1 / 7.4 / 4.3 us a layer, with 0.6: 14 us a round code, 16 English (DERIVED). At 4 rows partials (15.5) and cells share the link.
- One-row sites: 79 x 3.9 us (3.4 with @mix), directly behind the launch that computes the partials; +forward (MEASURED) lost 106 / 148 us, timing alone 21 / 48. Sites of 2 to 4 rows with relay: 2.0 us a row; plain's table: 0 to 70 us at best or a loss.
- Router pick of several rows: 4.8 us at 4 rows by bytes, but hidden: MEASURED 11.4 with stamp, its choice alone 8.5.
- Last site (rk_hc_site) sends cells without relay: 19.1 us at 4 rows, with relay and lines 7.8. DERIVED 7.5 us a round, before 0.6.
- Logs and tools: decode3/work/early (list.sh, list1.log, listk.log). The wait models count whole product boxes; a card writes only its share (into card 1: 60 KiB, not 240).

## 12-26 draft step: first sheet, its causes, bundle for climb42. Branch hy41/decode3-draft, commit 0b4d7851 on edab6dd9, worktree decode3/w-early
- MEASURED (14 logs + climb41): the median draft step is 1495-1512 us without @soon, 1527-1571 with it. Likely cause: doorbells behind 1, 3, 4 launches, the queue runs dry. Switch @first8. Judge by the median; means hold a few long steps (5-11 ms an entry).
- Verify pass follows the host's recording time (0.83 over 16 entry-cases of climb41), no effect of @spec8hs that holds.
- Arms: 8hs (sum + norm in one launch), j (small launches joined), k (unused slots skipped), w (bounds with four loads a wave under way). Whole step with real weights: same bits for k and kw at positions 1 and 2048, stops after 1, 2, 3 slots.
- hs_bound: MEASURED 33 us, simulator 20.8. w: simulator 22.3, score v2 0. Sixteen waves a group: simulator 27.2, dropped. The simulator does not show what costs the 12 us.
- Tools: work/draftstep: final.sh (all checks), replayskip.sh (replay without @copy, false marks), spread.py LOG (medians, long steps), score_wide.py, index.py.

## 12-26 host work beside the draft step, start of the verify pass. Worktree decode3/w-early on 056e1edc, not committed yet, folder work/verify
- MEASURED on the CPU (hostbench): merging the lists for 4/3/2/1 rows on three cards plus starting two threads is about 715 us a round; only one row count is used. In climb51 the host is done at 1037 to 1383 us in most of the listed long steps; the shortest steps of arm 5 (1198) are already there. Item: @keep.
- @keep: merged lists are kept and patched (core/hy41_rows_patch.hpp). Every changing word has a source in the rows' own lists; attention cores are worked out as rows_merge does. plantest: every position 0..2047, 1 to 4 rows, three cards: equal to freshly merged lists, except 9 / 6 / 1 positions at 4 / 3 / 2 rows just below 256, 512, 1024 (another kernel: merged anew). Patch 2 to 12 us a list. All tags and the engine's own lists: still to run.
- @ring5: the pass rings behind 5 and 10 launches instead of 1, 2, 3, 5. DERIVED 40 to 60 us a round.
- Draft step launch by launch, MEASURED: draftstep/sheet51.py (climb51 entry 13). Verify pass: verify/sheet.py, simulator plus older traces; 180 / 930 / 1429 us unexplained at 2 / 3 / 4 rows until trace9 (verify/trace9-run.sh).
- Not worth it: shared gate/up out of ffn_first (cutsim.py, firstsim.py), smaller groups there, other draft thresholds (thr.py).

## 12-26 attend + gate of several rows: what is shared, what sets the time. Branch hy41/decode3-draft, folder work/verify
- climb61: @ring5 and w KEPT, @keep misses its rule (round -12, -95, -53, +45). Commit 4bb59944 is in w5 18b727fb = eng29.
- @apart (commit 38904948, only with @mri): gate and core of the rmc kernels in two launches, for trace10 (verify/trace10-run.sh NAME ENGINE_FOLDER). CPU replay clean, no card run.
- SIMULATED, window layer, position 200, 2/3/4 rows: whole 25.3/28.7/32.0, gate alone 23.2/23.5/27.3, core alone 12.9/15.6/16.1 (attsim.py, attsim5.py). MEASURED 29.6/34.8/38.2 on card 1.
- Half the gate tiles in the launch change nothing at 4 rows (31.5 against 32.0) and cost 1 us at 3 rows: moving gate tiles away is worthless, as @kgate showed on the cards. One tile a group with the rows shared between its halves: 36.0/39.9, worse (attsim4.py).

## 12-26 attend + gate CLOSED: why the attention alone is slower than simulated (trace10)
- Tools in verify/: attrec.py (records gate / core / whole at positions 72, 152, 200, 264), attplay.py (one constant changed at a time), attcold.py / attjoint.py / attwhole.py (private copy /srv/dev-bulk/builds/hy41/decode3/simcold: every wave that meets a code line on its way waits; d6476e8ccf61 delays only the first), codegap.py (which launch starts with code nobody fetched). Logs beside them.
- 114 cycles a code line DERIVED from the choice of split_pick2 (5.28 us, about 5 KB, split NOTES 05:46), not fitted to trace10.
- Net MEASURED against cold + position mean SIMULATED: window 24.9/22.1/18.1 against 18.1/17.7/17.2 at 4/3/2 rows; index 15.6/14.5 against 15.2/14.2 at 4/3 rows. Rest 6.8/4.4/0.9 and 0.4/0.3 us.
- On top of cold code at position 152 no single constant fits the rest: L2 half as fast +2.7/1.8/0.7 but +2.6/1.9 at the index layers; address unit x4 +1.3/1.2/1.1 but +5.1 at index 4; L1/L2 latency x2 +0.5 everywhere; KV out of the L2 +0.1. trace10 has no time per position: growth with the position not checked on the card.
- Whole launch with cold code: window +0.0 to +0.5, index +1.4 (4 rows) / +2.9 (3 rows) us. rmq_k3/k4 fetch only rmc_win, not rmc_sp (12 launches a pass): 17 / 34 us a pass, 13 us a round.

## 12-26 ffn_first at 2 to 4 rows: cause = the cells on the link at the END of the launch. Design ready, not built
- MEASURED (trace9, net): cards 0/1/2 16.2/16.3/16.3, 18.6/19.6/18.7, 19.9/21.7/19.9 us at 2/3/4 rows; even over all 41 layers (spread under 1 us), Engram layers and layer 1 as the others; on card 1 even and odd layers differ by 0.5. trace9 has medians only, no best pass. 3 and 4 rows run the same kernel with the same work (simulated 15.72/15.69), the card needs 1.3 (x16 cards) and 2.1 us (card 1, x8) more: only what goes over the link explains that.
- Per row 261 cells of 16 B to two peers = 8352 B, sent by the 44 groups with 16 matrix rows, which finish LAST (SIMULATED cold, 4 rows: 13.6 to 16.8 us, shared part 9.8 to 16.1).
- Cold code (verify/firstrec.py) takes 1.0/1.0/1.15 us = 40/43/47 us a pass; 34/116/199 left on card 1.
- verify/firstlink.py: group ends of the simulator + one link in series. Card 1 at 5.0 GB/s FITTED: 16.2/20.3/22.0; at 6.85 (peer write, MEASURED elsewhere) 15.8/19.1/20.3. No other single constant grows from 3 to 4 rows.
- DESIGN: 8 matrix rows a sending group instead of 16 (86 groups; the shared part on 154), still 240. One constant, kSplitWalkRows in core/hy41_split_rows.hpp; a switch is needed for two arms in one load. Senders end at 11.5 to 14.3, the cells go out behind the shared part.
- SIMULATED card 1 at 6.85: 15.8/19.1/20.3 -> 14.3/16.5/16.7; link off, cold 15.5/16.8/16.8 -> 14.3/16.5/16.7; all off (d6476e8ccf61) 14.49/15.72/15.69 -> 14.50/16.24/16.33.
- Bits (verify/firstbits.py, made-up weights, card 1): all bytes written equal at 2, 3, 4 rows.

## 12-26 @walk8 built (57b76e2d on hy41/decode3-draft, base w5 7bfd9c57), not run on a card
- RowsOpts.walk and ArmState.walk are the matrix rows of a sending group (0, 16, 8), no constant any more. The kernel's s[0].q / s[1].q carry the number; split_first_walk_rows reads it, split_first_unwalk rebuilds the launch with it and refuses every other form; the engine's address check compares it with the arm and counts both forms. Same modules and code lists as split9/engrt.
- verify/walk8-test.sh (kernel sources on the CPU, made-up weights): 1 to 4 rows, three cards, every byte equal; every cell sent once; shuffled arrival in groups of 16 or 8 over cells with the old tag: refused until the last one is there, then the same bytes; each single missing cell found (4 rows).
- The receiver (vj_hy41_split_pick2.hip) knows no groups: every lane asks its own cells for tag and content; its only counter counts the rows of its OWN launch.
- verify/walk8-real.py: built modules, real weights of layer 14 (activations made up), three cards, 2 to 4 rows: ffn_first, cells into the peers' boxes, choice: 0 bytes differ.
- verify/walk8-arms.sh (DT=1 with @downrt, KEEP= without @keep), walk8-build.sh, walk8-replay.sh. Bundle /srv/dev-bulk/builds/hy41/decode3/walk8.
- rmq_k3/k4 -> rmc_sp: left out, needs nine blocks at 3 and at 4 rows (15.0 + 17.7 KB, 16.7 + 15.7 KB; SPREAD allows 8 of 4 KB).

## 12-26 ffn_out at 2 to 4 rows, growth of the whole pass, tails for the expert part (@site6)
- growth.py (trace9 net of 2.48 a launch, table per pass and per round), passcold.py / expcold.py / gucold.py / onecold.py (code free / 14 / 114 cycles a line in simcold; dram 520), logs passcold.log, expcold.log.
- ffn_out sends nothing (writes only to its own card) and card 1 is not slower: not the picture of ffn_first. SIMULATED free 12.63/13.26/14.44, cold 13.73/15.78/19.28, MEASURED 14.3/15.5/17.4. Growth 2 to 4 rows 125 us a pass, 102 of it simulated with warm code (arithmetic). @va3f (-68 SIMULATED) gave nothing on the cards, @touch lost.
- Nobody fetches its code: PACK down_rt -> rows_lane8_k4 loses its tail in tools/hy41_engine.cpp and names only k4. Same for gate/up -> down_rt and site -> first2_walk.
- Cold minus free, SIMULATED: down_rt 23: 2.2/4.0/4.4, 21: 3.4/-/5.2, 18: 3.9/-/5.0 us; gate/up 0.6/-/1.3 (left alone); ffn_first 1.0/1.0/1.15.
- AGAINST it: one row. The same model gives 0.7 to 0.9 (down_sl, 4.5 KB) + 0.3 (ffn_out, 2.5 KB) = about 41 us a step; the cards gave 0 (next1, nx-all 6860/6861 against nx-attn 6852/6866). At several rows the code is 20 KB and 6 to 9 KB. Never measured there.
- lists-exp.py -> /srv/dev-bulk/builds/hy41/decode3/verify/k-en3-rt-exp.txt; tests/test_hy41_code_pack.py PASS on the walk8 modules. Arms exp-arms.sh. No replay yet.

## 12-26 climb8: @site6, @walk8, @oneplain (branch hy41/decode3-draft, bundle /srv/dev-bulk/builds/hy41/decode3/climb8)
- One-row pass of N7 against the plain step: @t2last, @t2qk, @t2out are in it already (@trips2); @ahead is refused with @k, @soon does its work; @two reads nothing while @ram holds the rows of layer 1. Missing were @mix, @gate32-0 and the list lines of v-gu53. @oneplain = these three, no new kernel.
- @mix: vj_hy41_site4_send64_mix adds kSiteLineAt to the boxes, the rows form kSiteRowsLineAt; site_one_plan moves the boxes by the difference, so its lines lie where row 0 of the rows form has them. Tags and halves unchanged.
- Lines between the two cards that do not add are not written by @mix (4 of 16 waves). Own age mix_age; full_age for arms that read every line; such an arm behind one with @oneplain starts with cleared boxes.
- Kept lists: the low word of a moved box is "word plus constant" (kPlus in core/hy41_rows_patch.hpp); a carry would leave the high word without a source, then the list is merged as before.
- FORECAST 88 us a pass of one row = 60 (@mix, raw2) + 28 (climb22), MEASURED in the plain step: 16 / 13 us a round code / en. 134 of the 222 us stay unexplained.
- Files: climb8-run.sh, climb8-arms.sh, climb8-verdict.py LOG (the fixed rules), climb8-replay.sh, one-build.sh, list-one.py; logs one-test.log, climb8-{all,ones,tags,k1,pack}.log.

## 12-26 PREFILL at 128 rows: exchanges, sites, attend + values (work/prefill)
- Exchange now (vj_hy41_pre_ex_tx/_rx, whole engine): 16-byte cells with 3 values, so 32,768 bytes a row and card, not 24,576. relay.py (waves as packets, one server per link direction), 5.7 GB/s FITTED to v8-b32-speed (190 us a exchange at 32 rows; cards even within a few %, so it is link time, not waiting for a slow card). At 128 rows 742 us an exchange = 487 us a token DERIVED; the sheet's 424 is probably too low. The one other card number (pq2 ov1, 128 rows, 256 us) means about 6.2 GB/s, so the fit may be 9 % slow.
- Hiding: CLOSED by pq2 ov1, MEASURED: 22 to 31 % hidden on cards 0 and 1, -6 % on card 2. Two halves also pay the fixed cost of the dense launches twice (about 280 us a token, split's fit).
- DESIGN relay, us a token at 5.7 / 6.85 GB/s: today 487 / 406; lines of 15 values 391 / 326; relay with lines 257 / 220; relay with gated senders 199 / 166. Card 1 sends each half of the columns to its adder (0 or 2) and takes the sums; one vector each way over x8. Gated: cards 0 and 2 send their part i to each other only when card 1's part i has come. FP32, sum (p0+p1)+p2 as today. Two launches (send+add, take). order.py: 300 random orders PASS; controls stuck and overwritten found; the control with one box did not fail (one box seems to be enough, keep two).
- Not modelled: cost of polling, real packet size, x16 rate while x8 pushes back. Kernel not written.
- Sites: engine_v8 to v13 carry vj_hy41_prefill_attn.hsaco 6ca4e520, built BEFORE commit 3488452f (site join eight reads at a time), although prefill/src has that text. pq/v10 has it (43c7bce1). sites.py SIMULATED d6476e8ccf61: 154.6 -> 83.4 us, streams, post, out and partial sums bit-equal. 47 (simulated difference) to 63 (measured x ratio) us a token DERIVED.
- Values (values.py, SIMULATED d6476e8ccf61, trace of wave 0 of each group): today 352 groups of 4 waves, only 240 fit, second round half empty: window 90 % ended at 266 of 275 us; sparse late 264 groups, 24 start late: 90 % at 373 of 521. pq's even form (already in engine_v13/mod, never on a card): 275 -> 239, 521 -> 367: about 25 us a token DERIVED. Changes the order of sums (1e-7). Other parts per row block, host number only: window 5 x 2 waves 245, sparse 6 x 6 waves 420.
- Scores, by group count only (not traced): window 792 groups, all fit; sparse late 1408 of 1200 places; sparse early 88 groups, a serial chain (245 us MEASURED at 88 groups). pq's even score: window 256 -> 266, sparse late 519 -> 462 (SIMULATED 3d90b9a1ce3b): use it in sparse layers only.
- Open: values take 497 us on the card against 275 to 282 simulated, cause unknown.

## 12-26 Relay exchange for the prefill: BUILT, not run (branch hy41/decode3-relay, worktree /srv/dev-bulk/builds/hy41/decode3/w-relay, output .../decode3/relay)
- Kernel ops/kernels/vj_hy41_prefill_relay.hip (relay_tx, relay_rx), switch pf::relay_exchange, engine --relay and --with-relay (today and relay in turns, whole then relay, then backwards; last logits and all caches compared bit by bit). Proof and keep rule: proofs/hy41-prefill-relay/proof.json.
- Waiting: at most 120 groups of one wave a card (32 KB local memory claimed, 2 a unit), nothing else in the launch. Card 1 waits for nobody in the first launch. Cards 0 and 2: gate i waits for card 1 only, adder i for card 1 and gate i of the other card.
- No cycle: groups start in order, gate i before adder i. Take the smallest i that is not finished on both cards: everything before it is gone, so gate i has a place on both, needs card 1 only, ends; then both adders i end. Any start order, any number of places from 1. This rests on the dispatcher starting groups of one launch in order; if it did not, the 0.2 s limit ends the wait.
- Limit 0.2 s a wait, status 257 gate, 258 adder, 259 taking; the other waits of that card see the status and leave; engine stops with card, position, status.
- Stamp: 32 bit check over 15 values, tag (32 bit, one per exchange, no wrap), line number, sender and part/sum. A whole line of another exchange can never pass (odd factor). A torn line passes with 1 in 2^32 per look.
- Overwriting: two boxes by tag parity. Card 1 writes box t again at t+2, after it took the sums of t+1, which the adders sent after their launch t had ended. Same for sums: an adder sends t+2 only when card 1's part t+2 is there, and card 1 sent that after its launch t had ended.
- 08:4x: the object of the first commit loaded the second target address BETWEEN its two stores to the cards (205 waves on each adder card), against READ FIRST, SEND AFTERWARDS. Fixed in 57202fba (both addresses in registers before the first store). Found by `ORDER=1 object.py 32`: runs every wave instruction by instruction and looks for any load behind the first store to a card. Use it for any kernel that sends.
- isa.py of the simulator (single wave stepper, not the timed one) forgets the constant in `s_load ... s10 offset:0x18` and has no clock: reported 08:4x, worked around in object.py.
- Emulator: the wire first charged both links in series for the same bytes, that was the factor 2 (590 instead of 308 us). Now a queue out of the sender, then a queue into the receiver.
- EVERY WAIT ENDS, log: /srv/dev-bulk/builds/hy41/decode3/relay/test5.log (PASS, 0 failures): real group counts, 120 places as in the object, receivers first, 36 start orders x places 1 to 1000, each card 1 ms late at 128 rows, 300 random orders, each card absent, 30 planted errors, zeroed lines, every peer write inside its window.
- 12-26, change of arm (review of the coordinator): an all-zero line passes the relay's check at tag 3558 (line and kind fixed), so zeroing the boxes between two cases is NOT enough for the relay. Now the word 0x732C914E: refused by today's cells for every tag, by the relay up to tag 914010; the engine stops at 800000. Relay lines left in the boxes of 64 rows: 5 cells pass today's 16 bit check (for one tag each).
- Tags: today's exchange takes `>= 65535`, first_ex_tag at the start of a case; odd and even always in turns; never 0.
- Relay is way 12; merged with hy41/prefill edbea36c (dae6cc1b). Hashed decode code untouched. Relay together with split in one run is refused (its cells are not tested against the word).
- Stand-in: a replay with SLIDE_K=9 names `pre_relay +80` as an odd address: it is card and tag read as one 64 bit number (tag 1174 = 0x496), not an address. Another slide shows none.
- Start (COORDINATOR only): decode3/work/relay/run_cards.sh NAME; verdict by the keep rule: decode3/work/relay/verdict.py (tested with 7 kinds of faults).

## 12-26 Exchange behind the relay, 64 rows: what is left (us a token on the cards, 84 exchanges a batch; paper only)
MEASURED relay64a: relay 238.8 / 238.5 less than today (3171 -> 2933), bits equal. The absolute time of either exchange is NOT measured.
**1. Absolute time.** Fitting the measured gain: link rate 6.65 to 6.85 GB/s (x8), today 410 to 421, relay 171 to 183. DERIVED, one equation: a cost both forms have in common would not show. Cheapest measurement: stamps in ONE extra pass of a load that runs anyway. Engine has it: `--profile` stamps only the last pass, every launch, all cards. Rows "exchange attn" / "exchange ffn" then give both launches together; per launch is recorded but added up, separate rows for tx and rx need a second label (one line, not built).
  Use an additional round for it: the stamps make that pass slower, and its PASS SPEED line must not be compared. About 2.3 s a pass at 768 tokens (from 2933 us a token). Take off about 1.6 us of stamp per launch (MEASURED in trace9, decode).
**2. Floor.** Card 1 must send its part (3072 FP32 a token) and get the sum (the same), at the same time in both directions. 
  | link rate | values only | with check words (15 of 16) | relay (test_relay: waits, polls, 2 launches) | above the floor |
  |---|---|---|---|---|
  | 6.65 | 155 | 166 | 183 | 17 |
  | 6.85 | 151 | 161 | 178 | 17 |
  All DERIVED. The pure link model (relay.py, one launch, no polls) gives 171 at 6.85: 10 above. So waiting between launches, trips and polls together are about 10 to 17. Cards 0 and 2 are no limit: 1.5 vectors each way over x16.
**3. Fewer bytes at equal bits.** Card 1 calculates with all 3072 columns of all 64 tokens, and the sum must be (p0+p1)+p2 in FP32: one vector in and one out is the least. All rows and columns are used; parts are dense (`out`, `routed up`, `shared down` give every column on every card). The two exchanges of a layer cannot be one: the second product needs the site behind the first sum, and the site is not linear (norm).

**From 60 us a token on: NOTHING with equal bits.** Looked at, by ceiling:
| idea | ceiling | label | why not |
|---|---|---|---|
| site calculates token by token while the rest arrives | 55 to 73 = the whole time of the sites; I expect 25 to 40 | ceiling DERIVED (site 83 us at 128 rows SIMULATED, x 1.34 card/simulator), expectation ESTIMATE | expected value under 60; many waiting groups inside a calculating launch, the case in which ov1 (MEASURED) hid nothing at 96 rows |
| lossless packing of sign and exponent | about 28 | ESTIMATE (17 % at best, mantissas are random) | under 60, a form with escape for outliers |
| tx and rx in one launch | 17 | DERIVED | under 60. No waiting cycle on paper: order send i, gate i, adder i, take i on each card; the smallest unfinished i has everything before it done and needs only links of the same i, in that order. Rests on groups starting in order, as today |
| no check words | 10 | DERIVED | needs another way to see torn lines |
| last layer: only the last row | 2 to 3 | DERIVED | 1 of 84 exchanges |
Changes bits, so not proposed: exchange of the expert latents (1536 a token) in front of `routed up`. Even then the shared expert needs its own values and only half of the exchanges gain: about 14 (DERIVED).
Decision proposed: close the exchange of the prefill. It is 171 to 183 of 2933 and 10 to 17 above its floor.

## 12-26 Experts' own products at 64 rows: where 925 us go, two ideas (decode3/work/experts64)
Data: MEASURED v8-b32-speed (up and down of 41 layers on 3 cards, 32 rows, mean of 60 batches of the long text) and 16 launch shapes of layer 30 (v7-64-c0, v7-128-c0/-c2). Choices: ref golden/exact/long.experts.tsv, positions 0..1279 (the file ends inside a line; 1280..1919 are missing, so "at 1920" is answered with 1152..1279).
- Every card does a third of the rows of EVERY chosen expert, so the cards have the same tiles; they differ by at most 0.7 % in a layer (MEASURED).
- Tiles a layer, 64 rows, positions 0..383: 88.7 / 60.6 / 53.7 / 87.9 of 8 / 4 / 2 / 1 tokens = 291 for 249 distinct experts; 89 % of the places used. Positions 1152..1279: 90.1 / 59.9 / 51.4 / 88.6, no difference.
- Waves: a tile is 4 groups of 4 waves up, 6 groups down. 240 (up) and 360 (down) groups stay and take tiles in turn, so a launch runs in ROUNDS: 1.99 / 1.48 / 1.24 / 1.97 a class; the last round starts late and is partly empty.
- Model (model3.py): tile time from waiting, arithmetic and memory lines. Counted from the module: instructions, 64-byte lines a block (weights cost 1.41 to 1.94 times their bytes). Fitted: launch, waiting per format, one factor on arithmetic (1.10 / 1.26), exponent. Ranges below: fit without the 128-row launches and every third layer / fit on all.

| us a token, 41 layers (DERIVED by the model) | up | down |
|---|---|---|
| sum | 647 / 651 | 288 / 293 |
| arithmetic of the pairs | 156 | 78 |
| empty places in tiles | 19 | 9 |
| unpacking the weights (770 to 930 instructions a block of 256, counted) | 144 | 73 |
| 4 launches a layer (8 in layer 15) | 75 / 63 | 47 / 41 |
| last rounds not full | 62 / 56 | about 0 |
| waiting for x and for lines (the rest) | 191 / 213 | 83 / 96 |
| for comparison, reading at 842 GB/s: weights / whole lines / each expert once | 141 / 223 / 120 | 83 / 123 / 71 |

- Partial sums through memory: none, sums stay in registers. Barriers cost nothing extra, launches never overlap anyway.
- Checks. Left-out layers: 1.3 % (up) and 1.0 % (down) mean error, worst 4.6 %. Left-out 128-row launches: 0.82 to 1.08 of measured (down, 8 tokens is the 0.82). 
- tiles16: +127 / +101 predicted, +133 to +136 MEASURED. The same law without rounds gives +25 (check.py).
- WHY tiles16 LOST: only about 17 pairs a layer exist, so the new launch is one short round that costs a whole wave of 16 tokens, while the 55 single tiles of 8 behind it still need their own launch and usually as many rounds as before. The gain in arithmetic sits in rounds that were not full, so it does not shorten anything.
- NOT PASSED: dense and products. The law fitted on rows64a alone (dense.py, own constants) gives 347 for dense (MEASURED 269 to 278) and 103 for q_b, v_b, routed_up (84), 25 % too much both times; single launches are off by up to 44 %. So I take 20 % off every forecast below.
- Versions: fit.py (unpacking fitted) hit tiles16 at +135 / +114, but with unpacking far above the count; with the count and no memory term (model2.py) it fell to +40 / +35. Memory lines (model3.py) were added after seeing that, because small tiles came out too fast. tiles16 is therefore not a blind test of model3.

IDEAS (both keep the tiles and the order of sums, so the same bits as today and the same error against double, 1.18e-6 for the layer 30 FFN; to be proven in the emulator)
- B, wide loads of x for the four older formats. IQ4_XS reads x with 128 loads of 16 words a block at 8 tokens, the others with 256 loads of 8 (counted). MEASURED at 32 rows: up 684 to 799 us a layer in layers 1 to 29 (without 15) against 494 to 560 in 30 to 41, with fewer bytes. Forecast 144 / 143 us a token, after the 20 % about 115. Upper bound: it assumes that ALL extra waiting comes from the loads; 96 to 128 table reads a block in LDS are the other suspect.
- A, one launch for all four classes, largest tiles first, one list: no last rounds in between, one launch instead of four. Forecast 151 / 130, after the 20 % 104 to 121. Risk: the four codes together are 45 KB (IQ4_XS), over the 24,576 B limit and over the 32 KB instruction cache; needs shorter loops, and that cost is not in the forecast.
- A and B together 238 / 209, after the 20 % 167 to 190. At positions 1152..1279 the same within 7 us.
- PROBE, one card, one job: real choices and weights of layer 20 (IQ3_S up) and layer 30 (IQ4_XS), positions 0 and 1152, today / B / A, both orders. Forecast up at position 0: layer 20 today 1155 to 1159, B 843 to 847, A 872 to 896; layer 30 today 847 to 848, A 735 to 768. Proposed rule: KEEP from 70 % of the forecast saving: B at least 215 us in layer 20; A at least 185 in layer 20 and 60 in layer 30. If B misses, the table reads are the cause and B is closed.
- Order: B first. Its load pattern already runs in IQ4_XS, and it does not touch the launch list.

## 12-26 Experts, idea B: wide reads of x, one-card probe BUILT, no card number yet (branch hy41/decode3-wide, proof hy41-prefill-wide)
- Kernel vj_hy41_prefill_wide.hip, own module, names _v9_: up in IQ3_S, IQ3_XXS, IQ2_S, IQ2_XXS, down in IQ3_S, IQ3_XXS, tiles of 8, 4, 2, 1. x in reads of 16 words, two in flight, codes unpacked meanwhile. Today: one read of 8 words in flight, a wait after every 8 products (order.py, read from the built code). Counted: 256 -> 128 reads a block at 8 tokens, arithmetic and rounding instructions the same.
- 24 kernels, at most 53 registers, no spills, largest 16.8 KB (limit 24.6, cache 32). First build spilled scalar registers at 2 tokens; now 4 quads a step. Fewer waves fit than today in down at 2 tokens of IQ3_XXS and at 1 token of IQ3_S (5 instead of 6).
- MISTAKE IN MY PROPOSAL: layers 20 and 30 measure only ONE of the six new forms (IQ3_S up). Layer 30 is IQ4_XS throughout and serves as control, today against itself; layer 20 down too. With 20 and 30 alone the block can reach at most the 11 layers of IQ3_S up (model: about 53 us a token, under the line of 60). Layers 3, 10, 17, 20, 30 measure all six. The rules stay as fixed; the coordinator chooses the layers.
- How the probe applies the rules: a form = direction and format; 5 % both ways in EVERY measured layer of it, medians of 5 rounds each way, submit included in both; scaled by tiles a layer x measured time a tile; layer 15 counts half for each of its two formats; a form not measured counts 0. All cards have the same tiles (at most 0.7 % apart, MEASURED at 32 rows), the probe uses card 0's weights.
- Found by the planted errors: the address check let a shifted up matrix pass, because the buffer is as large as the largest format needs. Now exact addresses.
- Simulation: one batch and one direction a start, else over 700 MB.

- CPU result (check_wide.log, ALL PASS): 192 launches on real weights and 18 replays with real choices (layers 3, 10, 17, 20 at positions 0 and 1152, layer 30 at 0) equal today bit by bit; error against double at most 1.92e-7. SIMULATED d6476e8ccf61, a remark only: up -30 to -36 %, down -23 to -33 %, controls within 0.5 %.
- Simulator bug found and reported (maintain.py 20261226-120333-0): an unaligned word across two neighbouring 512 MiB pieces counts as outside memory. Hit today's kernel, not the new one. The probe keeps every buffer inside one piece.
- The simulator also pauses while a card measurement runs (up to 15 min a launch): not a hang.
- Start: decode3/work/experts64/run_wide.sh NAME CARD [20,30 | 3,10,17,20,30], coordinator only.

IDEA A UNDER 32 KB, on paper only: today every kernel writes out both halves of a block of 256 weights, and for IQ4_XS the two halves are the same code (vj_iq4_half_v7 is called twice). As a loop over the two halves the four classes need about 8.2 + 5.8 + 4.5 + 3.9 = 22.4 KB instead of 45 KB (ESTIMATE: half of each measured text), plus the choice of the class, so under 24.6 KB with little margin. The formats with code books need the upper half shifted down first, as the tiles of 16 do (vj_second_half, about 20 moves a block, 1 %). Open: registers are those of the largest class (48 to 53) for all tiles, and units that work on different classes share one instruction cache. Not built.

## 12-26 Wide reads: card result, engine ways 17 and 18, corrected model
- wide64a MEASURED (card 0, 64 rows): all six forms count, 204.3 us a token over 41 layers, line 60: BUILD IN. 2.38e9 values with today's bits.
- Engine: branch hy41/decode3-wide-engine on 87bfce4d, worktree /srv/dev-bulk/builds/hy41/decode3/w-wen, build .../decode3/engine_wide1. pf::wide_experts, off by default. Way 17 wide = exact64 + wide, promises the bits of exact64; way 18 fullwide = full64 + wide, partner group 2 (fullmath). Arms only, 64 rows only. Every list of every way is compared with the formats of the layers; a layer with the other form stops the program (planted: layer 20). modcheck with the recipe of the new module: decode3/work/wen/modcheck.py, to be merged into prefill/work/modcheck.py.
- Start: decode3/work/wen/run_wen.sh NAME, coordinator only. verdict.py prints the decision by the rule: 100 us both ways and every bit.
- WHICH TERM WAS WRONG (model3.py: 143 raw, 115 after my cut of 20 %; card 204): 1. the cut itself, -29: it was taken from other products, for the experts the raw model was too LOW. 2. waiting of today's kernels, -61: fitted at 32 rows as a constant for every block; but they wait after every read of 8 words, and there are 32 x T of them, so waiting grows with the tokens of a tile, and 64 rows have more tiles of 8. The new forms were met within 5 %. "Upper bound" was therefore wrong as well.
- Corrected (model4.py, waiting = l0 + lo x T for reads of 8 words). Fitted WITHOUT the ten rows, a real test: saves 168; today's times within 4 % except layer 17 down (16 % low). Fitted with them: 185. Layer 17 down stays unexplained.
- Idea A again (all classes in one launch, 22.4 KB, paper): 55 to 62 us a token on top of wide (DERIVED from the corrected model; its joined launch was never held against a card; the shared instruction cache is not in it).
- Left of the experts with wide: 772 to 791 us a token (DERIVED): launches about 92, waiting about 30, about 670 arithmetic, unpacking and weights in rounds; of these 234 products and 217 unpacking by instruction count, the rest unfilled rounds and issue losses.
- Narrow reads of x elsewhere (counted in the built modules): q_a+gate and the other dense products (vj_hy41_pre_gemm_*): no, 128 reads of 16 words, two in flight; the dense form (vj_hy41_pre_diag) has no scalar reads of x at all. Decode experts (climb8): gu for four formats read 16 words, down in 16 words (sl) or by vector loads (x64, rows); only gu IQ4_XS (gu_s64_sl_23) reads 8 words at a time, two in flight and ahead of use, not one with a wait after each.
- Same bits as today, whole lists in the emulator: 32, 64 and 128 rows over 21 layers with made-up weights (all formats), 64 rows also in two batches; single launches on real weights of all 41 layers. The arms stay at 64 rows, as agreed with lane prefill. The replay's stand-in returns zeros: it proves lists and addresses, not bits.

## 12-26 Whole-step trace of fullwide, 64 rows (work/trace, prepared 14:18, no card numbers yet)
- Kept tools: --profile gives a mean per part, layer and card over a whole pass; time_sheet.py takes the busiest card per part, so its blocks do not add up to the batch and waiting stays hidden inside the exchange. mri-export reads decode logs. None has windows or a common clock.
- Added to the engine (commit on hy41/decode3-wide-engine): --fullwide --trace FILE --trace-at POS:LEN. Three passes in one load: plain, stamped, plain; raw ticks of every launch, host times, chosen experts. engine_trace1, modules byte-equal to wen1920b.
- work/trace/sheet.py: blocks add up to the plain batch (assert), mean of the three cards; waiting = from the own start of an exchange to the start of the last card; clocks of the cards fitted from the exchanges per segment. Stamp cost spread evenly over the launches: an assumption, small launches may be off by a part of a us.
- Tested on made-up traces only: waiting 9.7 / 9.2 found, 9.3 to 9.6 true; clocks known to +-2.9 us. Exchange floor assumes 6.85 GB/s on the x8 link.

## 12-26 Experts after trace64a: where 737 us a token go (experts64/trace5.py, fit6.py, ideas6.py, pairs8.py)
- 3896 expert launches with their exact number of tiles. Raw data show STEPS at every 60 groups (up IQ4_XS, tiles of 4: 120..179 groups 113 to 121 us, 180..239 147, 240..299 184): a launch costs its fullest unit, and four classes pay that four times a direction and layer.
- Staircase model, fitted on two thirds of the layers, 3.1 % median error on the others. DERIVED: 737 = rounds if spread evenly 563 + last wave 68 + code 58 (about 1 us per KB) + fullest unit 46. An earlier variant without steps splits the rounds: products asked 237, empty places 29, unpacking 206, issue losses 70, weight reads above arithmetic 30.
- Waiting for x: zero since the wide reads. Weight bytes reach only about 520 GB/s in the model; bytes explain it better than lines (tested), cause open.
- Ideas, DERIVED us a token: four classes in one launch 88, with the halves of a block as a loop 115; pairs (8+1, 4+2) 62; IQ4_XS weights as pairs of floats from LDS 36 more, later. Dropped: overlap without barrier (launches of one queue never overlap, COMMON.md), code-book rows kept over several tiles (few experts have two tiles of 8), order of tiles alone (0 to 2).
- BUILT: vj_hy41_prefill_one.hip, branch hy41/decode3-one on 11434b13, 8 kernels vj_hy41_pre_{up,down}_FORMAT_one, at most 23.9 KB, 49 registers, no spills. Bits equal on real weights of 41 layers (172 lists).
- SIMULATED d6476e8ccf61, layer 20 up at position 0: today 809.7 (card 811.0 to 815.8 for the same batches' mean), one launch 646 with 240 groups, 627 with 300. Down layer 30: 374 today, 317 with 240, 321 with 300, 387 with 360 groups.
- Replay of layer 30 up went over the 700 MB of sim.sh (killed, rc 137): run it through heavy.sh.

## 12-26 Paper question: unpack an expert once for all its tiles, or an own form for leftover tokens? (experts64/once9.py, trace64a, all numbers us a token, DERIVED)
- Unpacking by tiles of 8/4/2/1: 62 / 43 / 38 / 63 = 206. Products 163 / 56 / 25 / 21.
- Once per expert: 11,903 tiles a batch belong to 10,177 different experts. Only 14.5 % of the tiles are a second one of the same expert, their unpacking is 28 at most. The price is worse than the gain: the unpacked numbers of a block are 256 floats a row; kept in registers there is no room beside 16 sums, kept in LDS every tile pays the reads. Tiles of 16 (the same idea in one direction) lost 135 on the card. NOT worth a build.
- Leftover tokens, unpacking and product in one step: 33 % of the experts have one token, 20 % two. A table of finished products (16 codes x one x) is not possible with equal bits: today product and sum are ONE rounding (fused), a table rounds the product first. What keeps the bits is a table of the weights as floats (idea 2), it removes decode and conversion, not the product.
- But unpacking is not what limits small tiles. Their weights (every expert once, no repeat possible) take 107 at 842 GB/s and 173 at the 522 GB/s of the model; their arithmetic with unpacking 163. Model for even rounds: today 546; tiles of 1 and 2 with NO unpacking at all 533; weights at 842 GB/s 523; both 468. Each alone brings 13 to 23, only both together 78.
- So idea 2 (IQ4_XS as floats) is worth about 20 behind idea 1, not 36.
- The question worth asking next: why do weight reads reach 522 instead of 842 GB/s? Unknown. Suspects: a row is read in pieces of 16 bytes a lane, and neighbouring rows lie 6 blocks apart, so a 64-byte line is fetched for a few lanes only and may be thrown out before the rest is used. A test needs a kernel that only reads, in today's order and in whole lines.

## 12-26 Probe of the one launch, second version (hy41/decode3-one 0d75a814, on 929d4c54)
- Only the form with looped halves exists: without the loop the four classes are about 45 KB, limit 24.6. One launch 22.4 to 23.9 KB, no launch and no group waits for another.
- MY ERROR, fixed before any card run: the first version ran every list once before timing it, so the code was warm; in the engine it is cold. That would have favoured the one launch (its 24 KB fit into the cache, four kernels do not). Now the other direction runs before every timed list; warm is printed as a remark.
- Cases for bits: 16 experts with all 64 tokens (three classes empty), every class once at its cap. Real choices of trace64a, both ranges. Line 60.
- 240 groups for all forms. SIMULATED 300 was 3 % better for IQ3_S up and 7 % worse for IQ4_XS up: not tuned further on one batch.
- 15:27 check_one.log ALL PASS: 14 real batches and 10 made-up lists replayed. SIMULATED: up -5 to -20 %, down IQ4_XS -11 to -16 %, down IQ3_XXS -6 %, down IQ3_S +4 % (layer 10) and -6 % (layer 17): this form will probably miss the 5 % and keep its four launches. Start: experts64/run_one.sh NAME CARD.

## 12-26 one64a: one launch OUT, 46.0 us a token (line 60), bits equal. Cause (experts64/lines9.py, needs the 10 card rows)
- Not the cause: cold code (cold and warm nearly equal), the half loop and the scalar counts as such (IQ4_XS and IQ2_XXS have both and gain 8 to 18 %).
- Cause, DERIVED: in IQ3_S, IQ3_XXS, IQ2_S both halves of a block lie mixed in the same 64-byte lines; the half loop reads those lines twice (x1.7 to 1.85), the approved form reads a block once. The replays already showed it (memory work of the one launch x1.5 to 1.85 of the four launches together, IQ4_XS x1.0), I did not look at that column. The simulator priced it too low.
- 522 GB/s: the model counted bytes. Counted in whole lines (a block of 66 to 136 bytes touches 1.41 to 1.94 times its bytes, border lines are fetched again with the next block) the fit gives 767 GB/s and is as good (held-out 0.605 against 0.615). DERIVED, not separately measured.
- lines9.py detail, up side: of 736 us a token at most 30 come from border lines read again (DERIVED; tiles of 1: 22, of 2: 6.5, of 4 and 8: 1). At most 13 of them are lines shared by neighbouring rows.
- Paper answer "can the way rows are given to waves avoid them?": practically no. All 64 lanes of a wave share one x column (read once, scalar), so they must be at the same block of different rows; the border line belongs to block b and b+1 of the SAME row, which are read one after the other. What would work without a new layout: keep the border words of a block in registers (about 15 more, only possible for tiles of 1 and 2) or lanes on neighbouring blocks (x no longer shared, sums in another order).

## 12-26 Second and last run of the one launch: every block read once (hy41/decode3-one, kernels _once, proof hy41-prefill-once)
- Formats with code books load the whole block, the half loop then moves the words of the second half down. IQ4_XS keeps _one. IQ2_XXS changed too: its looped form fetched 1.5 times the lines into level 1.
- At most 53 registers, no scratch, at most 23,780 bytes. No split into two launches needed.
- New gate before the card: lines_once.sh / lines_once.py, 64-byte lines of the weights counted in the replay, limit 1.05. simcount.sh makes an own copy of the simulator with three counters added; its times equal the original.

## 12-26 Base is now way 31 (128 rows): one launch, read once, recalculated from trace128a (experts64/r128.py)
- DERIVED: 38 to 45 us a token by the model, 32 to 38 after the 0.85 of one64a. Line 60 not reached: no card run, code stays on hy41/decode3-one (off by default).
- Why: 201 of 510 tiles a layer are tiles of 8 and carry 352 of 653 us; launches are twice as long, so four unfilled last rounds and four times cold code count half per token.
- Lines of weights at 64 rows: PASS, worst 1.044 (lines_once.py). Old IQ3_S up form 1.52 / 1.58 times: the cause of one64a confirmed in the simulator's count, not on a card. 64-row replays stopped unfinished, check page never written.

## 12-26 Tiles of 16 at 128 and 256 rows, paper only (experts64/r16.py, ops16.py; model of trace128a, DERIVED)
- Tiles of 8 at 128 rows, 352 us a token: sums 182, issue losses 78 (a fitted factor of 1.3, cause unknown), unpacking 65, unfilled rounds and last wave 14 to 17, code 11 to 12, memory above arithmetic 0 (alone it would take 130 to 140).
- v8_t16 keeps today's bits (v15-b64-arms) and 57 to 64 registers. It lost for too few pairs and one launch more. Its half loop reads code-book lines twice; reading once needs about 13 more registers: over 64.
- Pairs a layer: 51 of 198 tiles of 8 (52 %) at 128 rows, 145 of 427 (68 %) at 256 (neighbouring batches of trace128a put together).
- Saving x 0.85: own launch -14 to -9 at 128, 10 to 13 at 256; pairs and singles in one launch 9 and 22. Lines 60 and 80: closed. Even all shared unpacking with perfect rounds is only about 22 / 31.

## 12-26 Where the factor 1.3 of tiles of 8 comes from (experts64/simstall.py, stalls.py, stall_vars.sh; SIMULATED, 204 tiles a launch, as many as at 128 rows)
- Share of SIMD time, up IQ4_XS / up IQ3_S / down IQ4_XS: issuing 78.3 / 75.2 / 69.0. Lost: wait for scalar loads of x 10.0 / 11.3 / 13.3; 1.06 cycles an instruction 4.7 / 4.5 / 4.1; behind the wave's own instruction 4.0 / 4.5 / 2.4; behind the issue of a scalar load 1.1 / 2.2 / 0.9; memory 0.8 / 0.7 / 1.0; scalar 0.3 to 0.4; LDS 0.1 to 0.5; SIMD empty at the end 0.7 / 0.8 / 8.6.
- Scalar waits are 43 to 46 % of the loss: under half. Ceiling with scalar loads that cost no time at all: -11.4 / -12.5 / -22.2 % (the last includes the empty end). About 67 us a token over all tiles (ESTIMATE), x0.85 = 57: under 60 even at the impossible limit. CLOSED.
- Card against simulator, time / (rounds of 60 x bare issue): down IQ4_XS 1.47 / 1.46, up IQ4_XS 1.40 / 1.27, up IQ3_S 1.29 / 1.21. For up 6 to 10 % of the card time is in no account.
- Not modelled: fetching of code beyond the first touch, 8-byte instructions.
- Kernels have 44 to 53 registers; five waves a SIMD are possible but slower (down IQ4_XS 300 groups 395 us, 240 groups 362).
- Side lead, down tiles of 8 with 240 instead of 360 groups (an argument, no new kernel): 412 -> 362 and 419 -> 362 us at 204 tiles, but 164 -> 180 and 130 -> 129 at 64-row lists. Depends on the number of tiles. Not checked at real counts of 128 rows.

## Number of groups per form and tile size (2026-12-26, no kernel, no card run) - CLOSED, reserve
- experts64/groups.py fits an occupancy model on the launches simulated earlier (d6476e8ccf61; mean error 1.7 %, worst 8.6 %; 16 of the 32 forms have only ONE simulated point, there the change with the group count is an ESTIMATE). groups2.py puts it on the real counts, scaled to trace128a. No new simulations.
- One fixed number per form, all launches: 25.2 us a token at 128 rows (up 14.7, down 10.5), 22.0 at 256 (7.2 / 14.8). x0.85 = 21 / 19. Best number for every single launch: 32.6 / 25.0, x0.85 = 28 / 21. ESTIMATE.
- Larger than the model error: only down IQ3_S tiles of 8 with 240 groups, 4.2 / 6.9 us, x0.85 = 3.6 / 5.9.
- Best: down t8 240 (IQ3_S), 300 (IQ4_XS); up t8 300 for IQ4_XS, 240 for IQ3_S. 4, 2, 1: next to nothing.
- Host constant per launch (hy41_prefill_model.hpp 8c01a729, up_gx / dn_gx, sent as launch size and as pad). Bits: pad is only the step of the wg loop (vj_hy41_prefill_wide.hip 76, 90; expert.hip 423, 441, 464, 485); row and tile come from wg alone.
