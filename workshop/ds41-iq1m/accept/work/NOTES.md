# accept: notes

## Current state (2026-12-25 05:25, Round 6)
- **Branch**: `iq1m/accept`, HEAD `d4b4e5bd` (merged `overnight/staging` `9caa4166` `mega12`, `git status` clean, `gate/merge_gate.py 9caa4166 HEAD` 100% PASS).
- **Loop state (`loop.py accept`)**:
  - Cycle 1 (`accept-rr-fused-policy`, `1b6f7b95`) closed.
  - Cycle 2 (`accept-predraft-skip`, `0922d5cf` + `397990b7`) **PROVEN ON REAL SILICON** in `c2_v3_engram_m12` (`rc=0`, `LEARN 820 -> 2105 us/step`).
  - Cycle 3 (`accept-engram-overlap`, `397990b7` + `d4b4e5bd`, `711 us` credit): `MEASURE > RANK > LOOKUP > PROVE > CPU` complete; `CARD` run `c3_engram_p2c1_m12` (`prose2,code1`, `ARMS=15,5,0,12`, `FULL_LOGITS=1`, `N=96`) currently queued/running (`task-187`).
- **Ready binary**: `/srv/dev/projects/ds41-iq1m/accept/work/b/c3/iq` (built from `d4b4e5bd`, linked against `clmega/work/mod/m10`).

## Proven Real-Silicon Results (`c2_v3_engram_m12.log`, `397990b7`, `mega12` `mod/m10`, quiet `nvme2n1` `busy=0.0%`)
1. **UPDATE 126 Point 4 & 5 (`accept-engram-overlap`: Layer-0-before-L1 + L1->L14 split + 1-thr `io_uring` `qd=128`)**:
   - Quiet-drive CPU bench (`cpu_engram_overlap.log`, `bitEq=1`): `pread64` `6058-6297 -> 1805-1915 us` (`-4143..-4492 us`); 0-thr `io_uring` 1-submit(576) blocked `3386 us` on `nr_requests=255` (dropped); 1-thr `io_uring` (`qd=128`, `IORING_REGISTER_FILES`) `6060 -> 1750-1821 us` (`-4239..-4310 us`, 65 -> 1 thread); M1 L1-only split `798 -> 541 us` (`-257 us/step`).
   - Real 3-card A/B in ONE load (`15: dspark-depth-5-engram-ahead` [`0x1f5b5ffe`, `split=0`] vs `5: dspark-depth-5` [`0x1f5b5ffa`, `split=1`, `io_uring`], `eng_mb == drv_mb` on every arm):
     - `prose1` (25 tok, `N=96`, 39 steps): 6-row Engram wait **`5.02 -> 2.14 ms`** (`l14 = 0.04 ms`), whole step `42.14 -> 40.43 ms` (`-1.71 ms`), `58.4 -> 60.7 tok/s` (`+3.9%`).
     - `prose_p512` (512 tok, `N=96`, 36 steps): 6-row Engram wait **`4.95 -> 2.07 ms`** (`l14 = 0.04 ms`), whole step `40.54 -> 37.85 ms` (`-2.69 ms`), `66.2 -> 70.5 tok/s` (`+6.5%`).
2. **Cycle 2 V3 Policy (`accept-predraft-skip`, `dspark-rr-fused-skip` arm 12 on `mega12` + new Engram overlap)**:
   - `prose1`: **`79.3 tok/s`** (**`96/96 PASS` exact greedy!**) vs `74.3` shipped adaptive (`+6.7%`, `-857 us/tok`) vs `74.3` plain (`+6.7%`) vs `58.4` old D5 (`+35.8%`).
   - `prose_p512`: **`88.8 tok/s`** (`91.4 tok/s` without Engram, only `2.8%` Engram overhead!) vs `78.7` shipped adaptive (`+12.8%`, `-1,435 us/tok`) vs `73.8` plain (`+20.3%`) vs `66.2` old D5 (`+34.1%`). (All draft arms differed from plain at pos 551/tok 39; `c3_engram_p2c1_m12` uses `FULL_LOGITS=1` for exact top-2 margins.)
   - Cut cold RAM expert misses `543 -> 355` (`prose1`) and `198 -> 167` (`prose_p512`), and Engram SSD reads `13.98 -> 6.66 MB` and `12.26 -> 6.35 MB` (`-48..-52%`).

## Refuted / Deferred Cycle 3 CPU Ideas (`explore_c3_mega12.py`)
- `0-thr io_uring 1-submit(576)`: blocked `3,386 us` inside `io_uring_enter` on `nvme2n1` `nr_requests=255` before Layer 0 could start (dropped for 1-thr `io_uring` `qd=128`).
- Direct non-linear per-slot `V[1..6]` EMA: regressed `GOAL_LIN` `177.5 -> 172.6`, `GOAL_CONC` `161.1 -> 158.8`, `M12_HARD` `71.8 -> 70.9` (unobserved slots drift without monotone 3-param tie; dropped).
- Per-hash-ID Engram cache: only `5.6%` hit rate on `prose_p512` (`~110 us/step < 200 us` gate floor; dropped).
- `DP-TREE6` (6-node branching tree): `+5.8%` fixed-M6 prose oracle (`2.581->2.732`), deferred until target `M6 <= 15 ms` (`GOAL_CONC` `167.9..170.0`).


## Cycle 4 (05:54, commit `5ea21077`, card `c4_genplace_p2c1`)
- **MEASURE/RANK/LOOKUP**: cold RAM-expert misses on prose2/held-out routes; compared 3 structures on CPU (`study_ram_experts.log`): prefetch draft experts (dropped: 0 gain at 236 lent slots + no router states), win32 last-32 slots (dropped: worse than LRU at >=128 slots), general balanced placement (selected; proof `accept-general-placement`, 450 us/step claim, 288 left).
- **CPU** (`cpu_general_placement.log`): 40x384 placement integrity PASS, capacity 79,833,968,640 <= 79,834,521,600 B, `ram_tier.replay` test-prose short `507.9->395.3 us/tok` (-0.68 ms/M6), full `1288.9->757.6` (-3.19 ms/M6); test-code short `330.6->196.3`, full `969.7->290.2` (-4.08 ms/M6); `--dry` PASS.
- **CARD** (`c4_genplace_p2c1.log`, rc=0, active PASS, peak 81 C): held-out code1 skip `10.051->8.466 ms/tok` (+18.7%, `cold_misses 93->4`, 96/96 PASS); held-out prose_p512 skip `11.267->10.866` (+3.6%, `167->90`, 96/96 PASS); **prose2 regression** `16.465->19.246` (-14.3%, `1163->2065` misses, 76/96 fail known rounding tie). GEN_ALL_P3 over-weighted fit-prose+fit-code vs 6-domain qual6 (`thinking .39->1.07%`, `tool .32->.76%` misses).
- **LEARN**: forecast 450 us/step confirmed on held-out prompts, refuted as universal placement (mean -319 us/step over 3 prompts on skip arm). Next: balanced domain-weight placement preserving qual6 diversity + fit coverage, re-test prose2/code1/prose_p512.


## Coordinator 05:57 CPU table (06:33)
- Held-out recorded routes available without cards: only 6 distinct texts (`test-prose` 1200t, `test-code` 1200t, noram `ref-code` 975t, `k83-code` 1024t, `giga-code` 1024t, `q-ref1-chat` 329t = 5,752 tokens); split into 30 non-overlapping windows (104-208 tok each) for the CPU study (`accept/work/study_30texts.log`). No other-language held-out route exists on disk; 33 new docs (10 dsmoe EN/DE chat + 19 fresh prose/code/chat/FR/ES/IT/PT/DE) prepared in `accept/work/place30/` but the route capture card run `place30_cap1` was refused by `gpuq: closed: HOLD: safety latch` at 06:17-06:32 (no CARD-LOG row).
- Table (slots=36 LRU, cold per window, measured 295us/M1 miss, 267us/M6 miss; mean / worst tenth): S315 M1 4.19/19.92 miss (1.24/5.88 ms), M6 22.32/84.14 (5.96/22.47 ms); GENPROSE M1 2.82/19.01 (0.83/5.61), M6 13.55/78.92 (3.62/21.07); BAL_w05 M1 3.12/19.34 (0.92/5.71), M6 15.32/80.15 (4.09/21.40); BAL_w10 M1 3.00/19.44 (0.88/5.73), M6 14.56/80.81 (3.89/21.58); BAL_w20 M1 2.96/19.99, M6 14.11/82.14. At 236 lent slots: S315 M1 1.78/M6 11.64 miss; GENPROSE 1.38/9.17; BAL_w05 1.52/10.06; BAL_w10 1.46/9.71. Worst tenth is dominated by a few hard windows where GENPROSE still beats S315.
- Prose2 cold-start check: in `c3_engram_p2c1_m12.log` M1 steps early vs late wall 17.41 vs 15.46 ms (target 14.50 vs 14.18); in `c4_genplace_p2c1.log` 16.99 vs 21.40 ms (target 14.32 vs 17.59). Misses are throughout the short story, not just the first tokens.
- Cycle 5 proof `accept-balanced-placement` is committed, CPU check PASS (`cpu_balanced_placement.log`), awaiting a card run; `c4` showed GENPROSE best held-out but prose2 regression, BAL_w05/w10 are the middle candidates.

## Cycle 5 (prepared 06:46, commit `ee519872`)
- **MEASURE/RANK/LOOKUP**: c4 held-out GENPROSE wins code1 +18.7%/prose_p512 +3.6% but regresses prose2 -14.3% (cold misses 1163->2065). Swept normalized per-token fit weight w on 10 traces: w=0.5 (BAL_w05, 12620 res, same 79.83GB cap) keeps qual6 coverage near old (thinking .50 vs .39, tool .45 vs .32, q6-code .66 vs .69) and cuts held-out test-prose 3.95->2.32% / test-code 2.48->1.04% misses; replay short -58.0/-81.8 us/tok (avg -0.42 ms/M6), full -362/-566 us/tok (-2.17/-3.39 ms/M6).
- **PROVE/CPU**: `accept-balanced-placement` committed `ee519872` (400 us/step claim, 256 left by history), `cpu_balanced_placement.log` PASS (integrity, capacity, replay, dry run `experts=12620 resident`).
- **CARD blocked**: `c5_balplace_p2c1` (`run_c5_balplace.sh`) and `place30_cap1` route capture both refused by `gpuq: closed: HOLD: safety latch`; prepared 33 new diverse held-out `.in` docs (10 dsmoe EN/DE chat + 4 noram refs + 19 fresh prose/code/chat/math/tool/FR/ES/IT/PT/DE) in `place30/`, `run_capture_cap2.sh` ready. No card run made; loop next step still CARD accept-balanced-placement.
- **Coordinator 05:57 CPU table**: `study_30texts.log` over 30 windows from all 6 distinct held-out route texts available on disk (5,752 tok): S315 M6 mean 22.32 misses/step (5.96 ms) vs GENPROSE 13.55 (3.62 ms), BAL_w05 15.32 (4.09), BAL_w10 14.56 (3.89), BAL_w20 14.11 (3.77); worst tenth GENPROSE 78.92 vs S315 84.14. Chat domain equal bad for all; prose2 cold-start is not just first tokens (early/late M1 17.41/15.46 ms c3, 16.99/21.40 c4).

## Round 7 / Cycle 6 (2026-12-25 10:05, commits `72f01ad4` + `e03b2a34` + `374df1f1`, cards closed per UPDATE 136/139)
- **Branch**: `iq1m/accept`, HEAD `374df1f1` (merged `overnight/staging` `c0eaeaf9` `downrows` bit 30; `git status` clean; `merge_gate.py iq1m/main HEAD` and `overnight/staging HEAD` both `rc=0` PASS; `SKILLS.txt` 10/10 sha256 PASS).
- **Loop state (`loop.py accept`)**:
  - Cycle 5 (`accept-balanced-placement`, `ee519872`) closed via `JOIN ee519872` (awaiting cards in combined one-load run).
  - Cycle 6 (`accept-ordered-overlap`, proof `e03b2a34`, impl `374df1f1`, `622 us` credited): `MEASURE > RANK > LOOKUP > PROVE > CPU` complete; next step `CARD`.
- **Coordinator 09:40 CPU Study on Missing Experts on Prose (`study_prose_misses.log`, `bench_cpu_expert.log`, `compare_cold_structures.log`)**:
  1. **Rejected-draft cold misses in M6**: on held-out `test-prose` (`S315`), **72.0%** (`6.99/9.70`, slots=236) / **64.5%** (`17.29/26.82`, slots=36) of cold misses belong exclusively to rejected draft rows under `prose2` kept hist (`1.70 tok/st`), **59.6%/52.6%** under `prose1` (`2.46`), **53.5%/46.9%** under `prose_p512` (`2.79`), **36.8%/31.5%** under `code1` (`3.80`); 84.0% (`slots=236`) are singletons (`m_rows=1`).
  2. **Predictability (`l-1 -> l`, draft `tokID`, prev step) — REFUTED**: strictly held-out on `test-prose` (`slots=236`), `l-1` top-1 recall 10.6% / prec 2.6% (`net -8.08 ms`), `p>=0.30` recall 1.8% / prec 14.0% (`net -0.20 ms`); `tokID` top-2 recall 6.0% / prec 1.9% (`-6.26 ms`); `prevStep` 0.0% (already in 236-slot LRU).
  3. **PCIe (12.98/6.85/12.98 GB/s) vs CPU RAM compute — REFUTED**: weighted prose cold expert = `6.564 MB` = **`224.8 us` PCIe** (`Q1_0/Q1_0 170.4`, `Q1_0/IQ1_S 192.5`, `IQ1_S/IQ1_S 236.7 us`). Real Threadripper 1920X benchmark (`bench_cpu_expert.log`, cold 276 MB DRAM, parity `0.0`/`2.3e-5`): DRAM read floor `25.8-26.9 GB/s` (`244-254 us`), AVX2+OpenMP FFN `m=1`: **`1,370 us` IQ1_S (9t) / `1,689 us` Q1_0 (6t)** (6–14× slower than PCIe, loses VRAM cache reuse, breaks GPU rounding).
  4. **Best Structural Idea — O3 Full Ordered Hot/Cold Overlap (`accept-ordered-overlap`, `VJ_IQ_ORDERED_OVERLAP=1`)**:
     - Root cause in `M6RoutePacker` (`core/ds41_iq1m_m6_step.hpp:542`): `all_late = ordered && count[2]` stalls all 3 GPUs dead idle behind cold SDMA on every layer with `>=1` miss under `VJ_IQ_EXPERT_ORDER=1`.
     - O3 splits tokens into `clean` (0 misses) and `dirty` (`>=1` miss), runs Shared + ALL Hot GU + Clean-Token Ordered Down in `hot_phase` overlapped with SDMA, then Cold GU + Dirty-Token Ordered Down in `cold_phase` (0 new GPU kernels, `bitEq=1` vs `all_late`).
     - Forecast (`compare_cold_structures.log` / `iron-rule overlap: false->true -2,397 us/step`): held-out `test-prose` M6 `1.92->0.51 ms` (**`-1.41 ms/step`**, 236 slots) / `5.42->2.47 ms` (**`-2.95 ms/step`**, 36 slots); high-miss `q-ref1-chat` (prose2 proxy) `13.55->10.27 ms` (**`-3.28 ms/step`**, 236 slots) / `21.98->17.18 ms` (**`-4.80 ms/step`**, 36 slots).
- **Ready ONE-LOAD Combined Build & Script (not submitted per UPDATE 139)**:
  - Binary: `accept/work/b/c6/iq` (`374df1f1`), modules: `accept/work/mods/m13_staging` (clean `overnight/staging` `c0eaeaf9` + `down_rows` HSACO, zero unmerged kernels).
  - Script: `accept/work/run_c5_c6_combined.sh` — runs in ONE single model load: `BAL_w05` placement (`c5`), same-load A/B arms `5,16,12,17` (`ordered_overlap=0` vs `1` on D5 and V3 skip, `prose_p512,prose2,code1`, `N=96`), THEN captures routes for all 33 held-out `.in` docs (`place30/in` -> `place30/out1/{all.trace,segments,counts}`).
  - Verified on CPU (`cpu_ordered_overlap.log`): 240/240 bit-exact O3 cases (`overlap_verified=220`, `down_rows_ok=129`, `live_q1_ok=216`, neg-control PASS), UPDATE 139 buffer-bounds check PASS, 33-doc `.in` validation PASS, `test_iq_m6_step` PASS, `test_iq_prefill_flow_m6` PASS, `DRY=1` + `preflight.py` PASS.
- **Next step when cards reopen**: run `bash /srv/dev/projects/ds41-iq1m/accept/work/run_c5_c6_combined.sh`, record Cycle 6 `CARD`/`LEARN` and Cycle 5 `RESULT`, then run `python3 accept/work/place30/analyze_routes.py` on the captured 33 held-out texts.

## Round 8 / Cycle 7 (2026-12-25 10:20, commits `e734b58f` + `6fdac49a` + `818ec719` + `f7635a67`, `CARDS_DOWN` still present post-reboot)
- **Branch**: `iq1m/accept`, HEAD `f7635a67` (`git status` clean; `merge_gate.py iq1m/main HEAD` rc=0 PASS and `merge_gate.py overnight/staging HEAD` rc=0 PASS; `SKILLS.txt` 10/10 sha256 PASS).
- **Runner rejection repaired (`e734b58f`)**: cherry-picked `d1ba9c62` (proof-only mega12 critical-path block name repair for archived upstream staging proofs `iq-m6-mode-table`, `iq-prefill-cpu`, etc.), clearing `merge_gate.py iq1m/main HEAD` to 0 FAILs.
- **Loop state (`loop.py accept`)**:
  - Cycle 6 (`accept-ordered-overlap`, `374df1f1`) closed via `JOIN 374df1f1` (handoff sent to `clmega/work/INBOX.md`).
  - Cycle 7 (`accept-engram-pin-scales`, proof `6fdac49a`+`818ec719`, impl `f7635a67`, `769 us` credited): `MEASURE > RANK > LOOKUP > PROVE > CPU` complete; next step `CARD`.
- **Cycle 7 LOOKUP (4 prose structures compared on `all16_traces.pt` + real `nvme2n1`)**:
  1. `DP-TREE6` + suffix-in-tree: `+0.0..+0.1%` at `mega12`/`mega13`, `+1.7%` (`162 us`) at `GOAL_CONC`, `-0.7%` at `GOAL_LIN`, suffix `+0.0%` -> dropped (`<200 us`).
  2. Deferred batched `Tp3Body::commit()` on skip steps: `+0.4-0.5 tok/s` (`~50-90 us`) prose, `-0.5 tok/s` code -> dropped (`<200 us`).
  3. 2-gram / per-hash-ID Engram weight cache: 2-gram weights `32.77 GB` (exceeds RAM budget), per-hash LRU `5.6%` hit (`~110 us`) -> dropped.
  4. **Selected — Layer-1 Engram Scale Pinning (`accept-engram-pin-scales`, opt-in `VJ_ENGRAM_PIN_SCALES=1`, default OFF)**:
     - `layers.1.engram.embed.scale` (`[384006168, 8]` `F8_E8M0`) is only **`3.072 GB` (`2.861 GiB`)**, yet causes **50.0% of all Layer-1 NVMe `O_DIRECT` random reads** (`144/288` on M6, `120/240` on 5 draft rows, `24/48` on M1).
     - Pinning Layer-1 scales in host RAM (with `/proc/meminfo` `>=8 GiB` headroom safety guard, UPDATE 139 offset/size bounds check, `POSIX_FADV_DONTNEED` after sequential load, `kUringMaxQd` `128->192 <= nr_requests=255`, `IORING_REGISTER_BUFFERS` `READ_FIXED`, and `reset_cold()` keeping pinned scales across same-load A/B arms) cuts Layer-1 NVMe IOPS by **50.0%** (`288->144`, bytes `-40.4%`) universally with 0 GPU kernel changes.
     - Verified on production `EngramRows` (`cpu_engram_pin_scales.log`): default-off PASS (`288` ops), `30/30` L1 + `30/30` L14 **`bitEq=1`**, neg-control + OOB token bounds PASS, real quiet-`nvme2n1` interleaved A/B: `M6_spec_L1_L14` `2607->1533 us` (**`-1,074 us`**), `M6_full_L1` `2542->1204 us` (**`-1,338 us`**), `M3_spec_L1` `866->382 us` (**`-484 us`**), `M1_skip_L1` `464->185 us` (**`-279 us`**).
- **Ready ONE-LOAD Combined Build & Script (not submitted while `CARDS_DOWN` exists)**:
  - Binary: `accept/work/b/c7/iq` (`f7635a67`), modules: `accept/work/mods/m13_staging`, `DRY=1` + `preflight.py` PASS (`PASS DRY_AND_PREFLIGHT_C7`).
  - Script: `accept/work/run_c5_c6_c7_combined.sh` — runs in ONE single model load: `BAL_w05` placement (Cycle 5), same-load A/B arms `23,21,18,22,19` (`ovl=0` vs `1` [Cycle 6], `pin=0` vs `1` [Cycle 7] on D5 and V3 skip, `prose_p512,prose2,code1`, `N=96`), then captures 33 held-out text routes (`place30/in` -> `place30/out1`).
- **Next step**: once `CARDS_DOWN` is cleared by coordinator, run `bash /srv/dev/projects/ds41-iq1m/accept/work/run_c5_c6_c7_combined.sh`, record Cycle 7 `CARD`/`LEARN` and Cycles 5/6 `RESULT`, run `place30/analyze_routes.py`, and coordinate with `clprose` (UPDATE 141) on fixing the `m=2..5` `+7.5 ms` step-time cliff (`flow_m6.hpp:1442,1516,1528`).

## Round 8–9 / Cycles 5–8 (2026-12-25 10:11–10:55, HEAD `e23ef53d`, merged `overnight/staging` `b7affe7f` `mega14`)
- **Cycle 6 (`accept-ordered-overlap`, `374df1f1`, `VJ_IQ_ORDERED_OVERLAP=1`) — PROVEN ON REAL SILICON (`c5_c6_c7_combined_cap33.log`, `RESULT 1400 -> 5270 us/step`)**:
  - Same-load A/B (`23` vs `21`, `BAL_w05`, `c0eaeaf9`, quiet `nvme2n1` `pre=0.0%`): **bit-identical tokens & kept lists** on both `code1` and `prose2`.
  - `prose2` (55.30 cold misses/step): M6 `target_no_engram_ms` **`51.45 -> 39.53 ms` (`-11.92 ms/step`!)**, whole M6 **`58.18 -> 45.88 ms` (`-12.30 ms/step`)**, end-to-end **`33.5 -> 41.0 tok/s` (`+22.4%`, `-10,435 us/step`)**; M2 `22.94->19.78`, M3 `29.50->26.44`.
  - `code1` (low misses): M6 `36.27 -> 36.13 ms`, `98.3 -> 100.0 tok/s` (`+1.7%`, zero overhead).
- **Cycle 7 (`accept-engram-pin-scales`, `f7635a67`, `VJ_ENGRAM_PIN_SCALES=1`, pinning 2.861 GiB Layer-1 F8_E8M0 scales + `io_uring qd=192 READ_FIXED`) — PROVEN ON REAL SILICON (`c5_c6_c7_combined_cap33.log`, `LEARN 1200 -> 1060 us/step`)**:
  - Same-load A/B (`21` vs `18` D5, `22` vs `19` V3-skip, `eng_mb == drv_mb` on all arms, bit-identical kept/tokens):
  - M6 Engram wait cut **`2.08 -> 1.02 ms` (`-1,060 us/step`)** on `code1` and **`2.07 -> 1.01 ms` (`-1,060 us/step`)** on `prose2`; plain M1 `0.60 -> 0.30 ms` (`-300 us/step`); `drv_wait_ms -32%`; `code1` D5 `100.0 -> 103.1 tok/s` (`-1.31 ms` whole M6), V3-skip **`113.0 -> 115.5 tok/s`**.
  - Note: `c5_c6_c7_combined_cap33` stopped at `82 C` thermal guard (`rc=75`, explained via `card.sh explain`) during `prose_p512` prefill after completing all 12 passes on `code1` & `prose2`.
- **Coordinator 10:27 Diagnostic + 33 Held-Out Text Route Capture (`margin_code1_cap33.log`, `597be14c`, `rc=0`, junction `75 C`, quiet `nvme2n1`)**:
  - Fixed top-2 margin print in `tools/iq_spec_decode.hpp` (`id1, v1, id2, v2, m, rel` for both arms; `"unavailable"` when `FULL_LOGITS=0`).
  - `code1` token 54 (pos 86) is a razor-thin **0.00487 logit tie swap**: plain `id1=24216 v1=30.055126 id2=10202 v2=30.050257 m=0.004869 rel=1.62e-4` vs draft `id1=10202 v1=30.115084 id2=24216 v2=29.965012 m=0.150072 rel=4.98e-3`.
  - Captured all 33 diverse held-out texts (`place30/out1`, 2,112 tok, `53.49s PASS`).
- **Cycle 5 (`accept-balanced-placement`) — REFUTED ON 33 HELD-OUT TEXTS (`place30/analysis_33docs.log`, `RESULT 400 -> -21 us/step`)**:
  - At 236 lent slots, `S315` beats `BAL_w05` and `GENPROSE` on BOTH mean and worst-10%: M1 `5.49/8.70` vs `5.53/9.17` vs `5.53/9.67`; M6 `33.99/53.38` (`9.08/14.25 ms`) vs `34.07/55.88` vs `34.22/59.97`. Default stays `S315`; O3 ordered overlap (`-11.92 ms/step`) is the universal cold-miss win.
- **Cycle 8 (`accept-m25-routed-dispatch`, `e23ef53d`, `VJ_IQ_M25_FAST=1`, `b/c8/iq` on `mega14` `b7affe7f`)**:
  - Unlocks already-shipped `flat + live_grid + paired + down_rows` (with `add_to_out=1`, `dr.n_tokens=6u`, `tok < m` guarded) across all 40 layers for `m = 2..5` (eliminating measured `+2.51 ms` `M5 > M6` inversion on `code1`).
  - `irongate/sim b7528db12e72` (`sim_m25_dispatch.log`, tight `m`-row `y_out`, 0 OOB faults): `down_rows` alone across 26 IQ1_S Down layers saves `-99.3 us` (`m=2`), `-463.7 us` (`m=3`), `-654.1 us` (`m=4`), `-989.6 us` (`m=5`).
  - `cpu_m25_routed_dispatch.log` + `DRY` + `preflight.py` + `merge_gate.py` all PASS; cool card run `c8_m25_ab_m14` (`code1,prose_p512`, arms `28,29,19,25`) queued/running (`task-256`).

## Round 11 / Cycles 9–10 (`held20_1` + `held20_2`, HEAD `97b3624e`, synced `overnight/staging` `f64b517d`)
- **20 Held-Out Natural Texts (`held20_1.log` + `held20_2.log`, both `rc=0`, peak `81 C` / `76 C` with opt-in `VJ_SPEC_PAUSE_MS=2000`, `1,260` generated tok, `64+64`, `plain` / `arm 19` [`m25=0`] / `arm 25` [`m25=1`])**:
  - **20-text aggregate**: `plain` **`77.33 tok/s`** (`16,294.1 ms`), `arm 19` **`80.86 tok/s`** (`15,581.9 ms`, `1.56 tok/step`), `arm 25` **`82.02 tok/s`** (`15,361.4 ms`, `+1.44%`, `-220.4 ms` / `808` steps = `-273 us/step`). `20/20` identical agreement/diff positions between `arm 19` and `arm 25` (`15/20` 64/64 PASS; 5 diffs at identical rounding ties).
  - **Paired per-text stats (`arm25 - arm19`, reported plainly to Coordinator 13:55)**:
    - All 20 texts: `mean +1.34 tok/s` (`med +0.80`, `t95=[-0.22, +2.90]`, `boot95=[-0.02, +2.82]`, `range [-4.00, +9.50]`, `13/20` wins; `ms/tok mean -0.175`, `t95=[-0.388, +0.038]`). H1 `+2.70 [-0.04, +5.44]`, H2 `-0.02 [-1.58, +1.54]`.
    - **Plain verdict**: Whole-text held20 `tok/s` gain is **NOT proven** (95% CI crosses 0) because 12/20 texts changed `steps`/`raw` via live `cost_table` feedback and `arm 25` always ran after `arm 19` (`M=1` med `+0.14 ms` on 63% M=1 steps).
    - **Per-row `M=2..5` speedup IS proven**: `M=2 -0.31 ms` (`n=19`), `M=3 -0.53 ms` (`n=20`), **`M=4 -0.89 ms` (`17/17` wins, range `[-5.12, -0.01]`)**, `M=5 -1.16 ms` (`n=9`). On the `8/20` texts with identical `steps`/`raw`, `arm 25` wins `7/8` (`mean +1.54 tok/s`, `boot95 [+0.36, +3.43]`). Keep `VJ_IQ_M25_FAST` opt-in (default OFF).
- **Cycle 11 (`accept-chain-iv-prune`, in progress — `MEASURE/RANK/LOOKUP` recorded, simulating `3d90b9a1ce3b`)**:
  - Discovered `bmin` reduction bug (`iv_merge` takes `max(Tloc)` across 32 blocks instead of `min(bmin_block)`, inflating threshold by `+0.73..+0.96` logits) + unpruned 43,094-row `a.head` fallback scan in `vj_ds41_dspark_chain_iv_m5` (`ops/kernels/vj_ds41_dspark_head.hip:928-966`), causing up to `+1,180 us/draft` excess `draft wait` on IT/FR/ES/PT/DE/EN prose (`prose_it_restauro` `3,704 us` vs `en_email_thinking` `2,524 us`; `235.7 ms` excess over 20 texts).
  - Designed opt-in `vj_ds41_dspark_chain_iv_prune_m5` (`61V/75S/1164 LDS/0 spills`, `vj_strict_gate` PASS): fixes `bmin`, exact `approx+bias` fast certify (`s1 > T_global`), and coalesced 64-lane `__ballot` fallback pruning (`lg[r]+card_bmin >= global_s2 - 1e-4f`, seeded with fast-pass top-2). Skips `98.8-99.6%` of rows (`43,094 -> 159..523`), `320/320` exact `id1` & `margin` on real `prose1..3`/`code1`, `200/200` TP=3 CPU unit test PASS + `77/77` negative-control caught.
