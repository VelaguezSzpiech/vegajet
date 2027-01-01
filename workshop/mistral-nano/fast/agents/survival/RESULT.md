# Worker B — Independent Offline CPU Verification Result

Strictly offline CPU verification (`VJ_ALLOW_GPU=0`, no GPU, no `gpuq`, no network, no subagents, no model copies, no live edits). All outputs reside strictly under `/srv/dev-bulk/builds/m5n/fast/agents/survival/`. Read-only trees `P=/srv/dev/projects/m5n-fast`, `B=/srv/dev-bulk/builds/m5n/fast`, and `R=/srv/dev-bulk/builds/m5n/release` were not modified. **No GPU performance claims are made**; replay figures below are offline CPU model estimates only.

## Deliverables & Logs (outside `tmp/`)
- [verify_survival_and_replay.py](file:///srv/dev-bulk/builds/m5n/fast/agents/survival/verify_survival_and_replay.py) -> [calibration_and_shortlist.log](file:///srv/dev-bulk/builds/m5n/fast/agents/survival/calibration_and_shortlist.log)
- [test_w4_pack_and_map.cpp](file:///srv/dev-bulk/builds/m5n/fast/agents/survival/test_w4_pack_and_map.cpp) -> [w4_pack_and_map.log](file:///srv/dev-bulk/builds/m5n/fast/agents/survival/w4_pack_and_map.log)
- [test_planner_and_replay.cpp](file:///srv/dev-bulk/builds/m5n/fast/agents/survival/test_planner_and_replay.cpp) -> [planner_and_replay.log](file:///srv/dev-bulk/builds/m5n/fast/agents/survival/planner_and_replay.log)
- [SUGGESTED_FIXES.md](file:///srv/dev-bulk/builds/m5n/fast/agents/survival/SUGGESTED_FIXES.md) (separate from `P`, nothing applied to `P`)

## 1. Signed W4 Drafter Pack, Kernel Body, 65536 Shortlist & Full-Vocab Mapping — **PASS**
Compiled with `g++ -std=c++20 -g -O2 -Wall -Wextra -Werror -Wno-unused-function -Wno-unknown-pragmas -fsanitize=address,undefined -fno-sanitize-recover=all -D_GLIBCXX_ASSERTIONS`:
- **`DraftPlanes` (`P/tools/m5n/m5n_fast_draft_pack.hpp`)** vs clean-room scalar encoder (no LUT reuse):
  - Exhaustive 256×256 `(extreme, x)` coverage: exact codes and fp16 scales (`cos=0.99790077`).
  - Adversarial ties & edge values (`0`, `+127`, `-128`, `±127` tie -> negative extremum `-127` mapped to `-8`, `±1`, `±64`, negative `w.d`, `-0.0`, fp16 subnormal `0x0001` underflow to finite `0`, `rows=33` tail zero-padding): PASS (`cos=0.99845809`).
  - Boundary row counts `{1, 31, 32, 63, 64, 255, 256, 257}`: exact codes, scales, zero-padded tails (`cos >= 0.99785`).
  - Throws `std::invalid_argument` on: `rows==0`, `cols!=3072`, `rows>262144`, short `q`, short `d`, `NaN`/`+Inf`/`-Inf` fp16 scale, fp16 overflow on `60000 * 16`.
  - `$R/work/diag/real10.bin` (1024 rows): exact codes & fp16 scales (`cos=0.99630653`).
- **`vj_m5n_draft_w4.hip::project<1..4>`** fed directly by `DraftPlanes`:
  - Bitwise fp32 match against scalar ref across all 12 row counts `{1,31,32,33,63,64,65,255,256,257,1023,1024}` with guards and `y_stride = rows + 13`.
  - Rank-shard geometry tail/head workgroups (`21856`, `21824`, `grid=86`, last group valid `96`/`64`) at `M=4`: bitwise exact, guards untouched.
  - Verified `store_q8` layout in `P/ops/kernels/m5n/vj_m5n_mix.hiph` writes `3072` int8 bytes + `96` fp32 scales (`_Float16`-rounded, stride `kQ8RowBytes=3456`), matching `DraftW4KA::xq`.
- **65536 Shortlist (`B/freq64.ids`) & Full Vocab (`262144`) 3-rank mapping**:
  - `read_draft_map(B/freq64.ids, 262144)`: PASS (`size=65536`, `min=0`, `max=228724`, strictly sorted distinct, first 1000 control tokens present). Rejects empty, `32767/32769/65535/65537`, duplicates, unsorted, `>=262144`, `-1`, `+0`, `0x1`, `12a`, uint32 overflow.
  - 3-rank splits & `kDraftScreenWgs * 64 = 6144` stripe bijection: PASS for `65536 -> [21856, 21856, 21824]`, `32768 -> [10944, 10944, 10880]`, `262144 -> [87392, 87392, 87360]`, and `{1, 6143, 6144, 6145}`.
  - End-to-end 3-rank `w4_pick -> draft_cand_top2 -> read_screened -> draft_map` CPU simulation: PASS on rank boundaries, cross-rank ties (lower global ID wins, `margin=0`), same-thread top-2, `M=4` batch independence, and `NaN`/`+Inf`/`-Inf` coercion to `3.4e38f` abort.
  - `load_mtp` 3-rank row copy bijectively covers all 65536 `freq64.ids` entries.
  - **Note:** `low_options & 28` in `m5n_spec_engine.inc:291` unnecessarily requires `draft_map.size()==65536` even for `low_options & 4` (full vocab W4). See [SUGGESTED_FIXES.md](file:///srv/dev-bulk/builds/m5n/fast/agents/survival/SUGGESTED_FIXES.md).
  - **Shortlist target coverage on `B/public-mtp.jsonl` (9 traces, 2295 rows):**
    - `draft_in`: `16065/16065` (100.00%); `accepted_hit_in`: `3280/3280` (100.00%: `r0=2937, r1=165, r2=178`).
    - `target_in`: **`2153/2295` (93.81%)** — `code: 712/765 (93.07%)`, `edit: 754/765 (98.56%)`, `prose: 687/765 (89.80%)`. 6.19% of target tokens (10.20% on prose) fall outside `freq64.ids`.

## 2. Survival Calibration & Adaptive-K Planner Edge Cases — **PASS**
- **`B/public-mtp.jsonl` alignment & constants** (all 9 traces / 2295 rows vs raw `.mtp` files):
  - `FastOdds::observed[0..6]`: exact within rounding (`max_mean_err=0.0004`).
  - `FastOdds::fast[0..6][0..8]` (16 pseudo-obs + monotone PAV pooling): exact within rounding (`max_bin_err=0.0005`).
  - `low[1..4]` / `high[1..4]` previous-margin conditionals: exact within rounding (`max_lh_err=0.0005`).
  - `d=5` bridge: 29/114 reached `d=5` had `margin[4]>=6` (`acc>=6: 20`, `acc>=7: 8`); static `(reach[5]>=0.70 & margin[4]>=6)` hit 1/114 (`acc>=6: 1`, `acc>=7: 0`). At `d=6`, raw `prev_margin` groups have only `n=10..20` samples (`<2: 0.308`, `[2,6): 0.450`, `>=6: 0.300`).
- **Hardcoded prices vs `B/baseline.json`, `B/idx2b.json`, `B/joint/heads1.log`:**
  - 8K `pair[]`: `max_err=0.0049` (non-monotone: `pair[4]=9.16 < pair[3]=9.25`).
  - 8K `group[]` even entries: `max_err=0.0047` (non-monotone: `group[24]=18.33 < group[22]=18.95`).
  - 8K `solo_cal[]` vs `idx2b` `fixed/{stock,long,slab}` mean: within `[-0.008, +0.020]` ms.
  - 250K `mask/wide15` (measured M1/2/4 only): M1=`6.463` (+0.523 vs 8K cal), M2=`8.802` (+0.422), M4=`11.086` (+1.046).
  - `heads1.log` 1-rank head-only deltas vs `screen64`: `W4short` `+0.0485/+0.0197/+0.0183/+0.0261 ms`, `W4full` `+0.2770/+0.2550/+0.2438/+0.2459 ms` (`W4full` + `0.283 ms` = `0.560 ms > 0.500 ms` bridge cap).
- **Planner & zero-cost suffix assertions** (`test_planner_and_replay.cpp`, ASan+UBSan):
  - `allocate()` DP vs brute-force oracle across 400 randomized C1..C4 cohorts (incl. zero-reach & non-monotone curves): PASS.
  - Non-monotone `pair[4] < pair[3]` legitimately packs a zero-reach draft row for free: PASS.
  - `cost.ms==0 && draft_ms==0` yields `rate=+inf` (unprotected denominator; noted in `SUGGESTED_FIXES.md`).
  - `d=5` bridge & `d=6` stop exact boundary assertions (`reach=0.6999/0.70`, `margin=5.999/6.0`, `launch=0.499/0.500`, `limit=6/7`, `width=1/2`): PASS (heuristic does NOT check `next.rate > base.rate`).
  - `early_stop` cuts off at `d=1` on weak margin `0.1` and `allocate()` drops it (`runs=1, k=0`), whereas `strict` forces `d=3`: PASS.
  - `FastOdds` boundaries & `NaN` margin (maps safely to bin 0): PASS.
  - `ChatSuffix` match-length tiers (`9/12/13/32/33` -> `0.901/0.959/0.985`), `room=1/2`, EOS truncation (allocates 2 rows when suffix[0] is EOS; harmless), `balance()` clamp `[0.72, 1.48]`, live `carry` & `K=7` with strong margin `12` (`continued=3, prop[7]=3`): PASS.
  - Warm-start EMA lag (`alpha=0.12`) from 8K `solo[1]=5.94` to 1M `9.02 ms`: 19 observations to close 90% of gap.

## 3. Calibrated CPU Replay Summary (`B/public-mtp.jsonl`, C1/C2/C4)
*Offline CPU model estimates only — NOT GPU performance claims. All cohorts matched exact greedy tokens (255 transitions/chat).* Full CSV including `noSfx`, `w4short`, `w4full`, and `prop[0..7]` is in [planner_and_replay.log](file:///srv/dev-bulk/builds/m5n/fast/agents/survival/planner_and_replay.log).

Selected `screen64`, `suffix=1` rows (`mean_ms`, `dropped_rows / drafted_rows`):

| ctx | C | price_model | legacyK3 | strictK7 | earlyK7 |
|---:|---:|---|---:|---:|---:|
| 8192 | 1 | baseline8k | 1235.89 (138/781 = 17.7%) | 1268.32 (497/1137 = 43.7%) | 1226.45 (183/746 = 24.5%) |
| 8192 | 2 | baseline8k | 1627.91 (284/1569 = 18.1%) | 1632.45 (470/1650 = 28.5%) | 1621.50 (339/1486 = 22.8%) |
| 8192 | 4 | baseline8k | 2030.37 (522/3179 = 16.4%)* | 1994.44 (397/2851 = 13.9%) | 1984.60 (300/2740 = 10.9%) |
| 249984 | 1 | baseline250k | 1253.62 (90/732 = 12.3%) | 1271.88 (393/1024 = 38.4%) | 1247.18 (131/711 = 18.4%) |
| 249984 | 1 | idx2b250k | 1230.70 (113/719 = 15.7%) | 1251.72 (425/1028 = 41.3%) | 1224.59 (141/690 = 20.4%) |
| 249984 | 1 | wide15_250k | 1281.16 (146/694 = 21.0%) | 1293.53 (500/1062 = 47.1%) | 1252.11 (176/680 = 25.9%) |
| 249984 | 2 | baseline250k | 1633.21 (290/1497 = 19.4%) | 1644.70 (463/1612 = 28.7%) | 1618.65 (337/1448 = 23.3%) |
| 249984 | 4 | baseline250k | 2031.60 (535/2914 = 18.4%) | 1998.67 (463/2611 = 17.7%) | 1988.35 (392/2520 = 15.6%) |
| 1047552 | 1 | baseline1m | 1572.27 (107/751 = 14.2%) | 1557.82 (382/1071 = 35.7%) | 1524.54 (114/766 = 14.9%) |
| 1047552 | 2 | baseline1m | 2083.02 (307/1566 = 19.6%) | 2084.65 (470/1674 = 28.1%) | 2079.26 (354/1551 = 22.8%) |

*\*`baseline8k` C4 `legacyK3` line in log had stderr `active decode lanes 4` interleave over `522`; computed as `3179 - 2657 = 522` (cf. `idx2b8k`: `3181 - 2657 = 524`).*

Key offline observations (see `SUGGESTED_FIXES.md` for details):
1. `strictK7` drops 35.7%–47.1% of drafted rows at C1 due to forced `floor(1)=3`.
2. In public replay, `continued == 0` across all cohorts (no K6/7 reached).
3. `suffix=true` helped C1 in the replay model, but increased modeled ms vs `suffix=false` at C4 (`8192`: `1984.60` vs `1975.73`; `250K`: `1988.35` vs `1970.31`) and `8192 C2` (`1621.50` vs `1596.65`).

## 4. Integrity Check
- `sha256sum --quiet -c "$B/PROTECTED.sha256"`: **OK** (exit 0) after building and running all tests.
