# Spec5 Independent CPU-Only First-Control Audit (`s5raw`)

Strictly offline, CPU-only, read-only check on `P=/srv/dev/projects/m5n-fast`, `B=/srv/dev-bulk/builds/m5n/fast`, `R=/srv/dev-bulk/builds/m5n/release`. No GPU, no `gpuq`, no edits outside `/srv/dev-bulk/builds/m5n/fast/agents/s5raw`, no performance claims. `live.log` was read only through completed `S4_DONE` turns of the **first unmodified control** (`trial=first`, `arm=base`, turns `0..20`). Non-first completed turns (19 at time of snapshot) and the in-progress turn were excluded; we did not wait for the run to finish.

## Verdict: QAT **cannot** ship on this run

- **Unmodified control (`first`, `base`, `S5_SCREEN 0 763 6fa400524689fe3823e6696d224bf648e4d84b6a86f1aacd2be9ba1b53385a8e`) already fails `analyze.py`'s eligibility gates before the trained candidate is tested:**
  - All 5 `C=1` `K=0` vs `K=2` pairs diverge (`0/1560` checked tokens exact).
  - Unmodified `first` turn 4 (`recall facts`, `C=1`, `K=0`, `scale=0.00`) fails recall: **`0/3` hits (`exact=0/1`, `visible=''`, `hidden=843`, `ended='length'`)**.
- Because `analyze.py` (`eligible`) requires `not errors and replay == checked and facts`, this run's gate fails on the baseline control itself, and cannot be used to clear QAT for shipping.

---

## 1. First Unmodified Control Results (`trial=first`, `arm=base`)

Baseline readout digest in `live.log` matches line 1 of [readout-test.log](file:///srv/dev-bulk/builds/m5n/fast/spec5/readout-test.log): `6fa400524689fe3823e6696d224bf648e4d84b6a86f1aacd2be9ba1b53385a8e`.
Teacher turn 0 (`firstW1`, `c=10`, `k=1`, `n=640`) completed with `top1 638/640`, `pause=0`, `vr=109`.

### K=0 vs K=2 IDs and recall (completed turns 1..20, `prefix=249984`)

| Pair | Turns | C | Scale | Exact / Checked | First Mismatch | Recall K=0 | Recall K=2 |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| `direct prose1` | 1 vs 11 | 1 | 0.00 | **0 / 256** | req 0, pos 10 (`[1320,1327,75017]` vs `[1722,1327,5958]`) | n/a | n/a |
| `direct code1` | 2 vs 12 | 1 | 0.00 | **0 / 256** | req 0, pos 36 (`[42623,1398,7744]` vs `[30117,1398,19785]`) | n/a | n/a |
| `answer think_mix` | 3 vs 13 | 1 | 0.85 | **0 / 333** | req 0, pos 21 (`[31346,34776,1034]` vs `[20561,11247,34776]`) | n/a | n/a |
| `recall facts` | 4 vs 14 | 1 | 0.00 | **0 / 390** | req 0, pos 27 (`[1398,57488,1046]` vs `[2615,5204,1724]`) | **0/3 (exact 0/1, len 844, `hidden=843`, `visible=''`)** | 3/3 (exact 1/1, len 390, `hidden=379`) |
| `recall facts` | 5 vs 15 | 1 | 0.85 | **0 / 325** | req 0, pos 27 (`[1398,57488,1046]` vs `[2615,5204,1046]`) | 3/3 (exact 1/1, len 225, `hidden=214`) | 3/3 (exact 1/1, len 325, `hidden=314`) |
| `direct prose10` | 6 vs 16 | 10 | 0.00 | **2560 / 2560** | none | n/a | n/a |
| `direct code10` | 7 vs 17 | 10 | 0.00 | **2560 / 2560** | none | n/a | n/a |
| `answer think_mix` | 8 vs 18 | 10 | 0.85 | **5706 / 5706** | none | n/a | n/a |
| `recall facts` | 9 vs 19 | 10 | 0.00 | **3660 / 3660** | none | 30/30 (exact 10/10, len 366) | 30/30 (exact 10/10, len 366) |
| `recall facts` | 10 vs 20 | 10 | 0.85 | **3180 / 3180** | none | 30/30 (exact 10/10, len 318) | 30/30 (exact 10/10, len 318) |

Totals in first control:
- **`C=1`**: **0/5 pairs match** (`0/1560` tokens exact). Recall K=0 fails at `scale=0.00` (0/3).
- **`C=10`**: **5/5 pairs match** (`17666/17666` tokens exact). Recall K=0 and K=2 both 100% (`30/30`, exact `10/10` at both scales).

### C=1 vs C=10 cross-comparison on shared request-0 prompts

`prose1.0.ids != prose10.0.ids` and `code1.0.ids != code10.0.ids` (different prompt tails, diverging at pos 0 / 3). `think_mix.0.ids` and `facts.0.ids` are shared across `C=1` and `C=10`:

| Prompt | `c1 K=0` vs `c10 K=0` | `c1 K=0` vs `c1 K=2` | `c1 K=2` vs `c10 K=0` | `c10 K=0` vs `c10 K=2` |
| --- | --- | --- | --- | --- |
| `think_mix` (`sc=0.85`) | diverge pos **21** | diverge pos **21** (same IDs) | diverge pos **31** | EXACT (475) |
| `facts` (`sc=0.00`) | diverge pos **27** | diverge pos **27** (same IDs) | diverge pos **259** | EXACT (366) |
| `facts` (`sc=0.85`) | diverge pos **27** | diverge pos **27** (same IDs) | diverge pos **137** | EXACT (318) |

This isolates the **initial** divergence at pos 21/27 to **`c=1, K=0` (the scalar `M=1` path)**: `c=1, K=2` agrees with `c=10, K=0` (and `c=10, K=2`) right past pos 21/27, only diverging later (pos 31, 137, 259).

Step-width histograms (`steps_by_rows` from `VJ_M5N_LANES`):
- `C=1, K=0`: strictly `M=1` (`sbr=[(1, N)]`).
- `C=1, K=2`: `M ∈ {1, 2, 3}` (1–3 scalar `M=1` steps per turn: t11 `(1,3)`, t12 `(1,2)`, t13 `(1,1)`, t14 `(1,2)`, t15 `(1,1)`).
- `C=10, K=0`: t6/t7/t9/t10 strictly `M=10`; t8 `M ∈ {4..10}` (no `M=1`).
- `C=10, K=2`: t17/t18/t19/t20 have `M ≥ 2`; t16 (`prose10`, `id=8`, `lane=8`) includes `(1,2)` yet still matches t6 `256/256`.

All first-control turns have `bad_cache=[]`, `bad_rounds=[]`, `bad_decode=[]`, `bad_first=[]`, `sparse_mixed_steps=0`, `steps_ahead=0`, `steps_dropped=0`, `pause=0.0`, `vr ∈ [109, 118]`.

---

## 2. Dispatch Audit: Scalar vs Batch (`M5N_SWARM4_BENCH`, `M5N_SPEC5_AB`, and separate Fast builds)

Build flags verified from [ab-build](file:///srv/dev-bulk/builds/m5n/fast/spec5/ab-build), [host](file:///srv/dev-bulk/builds/m5n/fast/swarm4/host), [build_swarm_stage.sh](file:///srv/dev/projects/m5n-fast/tools/m5n/build_swarm_stage.sh), and [build_engine.sh](file:///srv/dev/projects/m5n-fast/tools/m5n/build_engine.sh):

- **`M5N_SWARM4_BENCH` / `M5N_SPEC5_AB` (`spec5/ab`):** defines `M5N_LONG_SWARM`, `M5N_TEN`, `M5N_WIDE30`, `M5N_RADIX`, `M5N_PACKED`, `M5N_SWARM4`, `M5N_WAVE_SPLIT`, `M5N_FUSED_ROWS`, `M5N_STACKED_SELECT`, `M5N_PACKED_SCORE`, `M5N_SCORE_COARSE=2`, `M5N_SCORE_FINE=1`, `M5N_FULL_CHUNK`, `M5N_CONCISE`, `M5N_INT8_ROWS=1`, `M5N_SWARM4_BENCH`, `M5N_TAGS`, `M5N_TURBO_MAX=100`, `M5N_SPEC5_AB`. **`M5N_FAST_ARENA` and `M5N_FAST_BENCH` are NOT defined.**
- **Separate Fast builds (`build_engine.sh` with `M5N_PACKED=1`):** define `M5N_FAST_ARENA` (line 94) and do **not** define `M5N_SWARM4`. Default `low_options=3523` ([vj_m5n_engine.cpp#L675](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L675)), which includes bit `256` (`canonical_row()` true) and `use_scalar_radix()` true (unless overridden by `M5N_FAST_BENCH` `low`/`bench_flags`).

### Proven dispatch split in `spec5/ab` (`M5N_SPEC5_AB`) and `M5N_SWARM4_BENCH`

1. **`canonical_row()` is forced `false`:**
   - In [m5n_swarm_bench.inc#L120-L129](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_swarm_bench.inc#L120-L129), `M5N_SPEC5_AB` sets `e.low_options=0`, `e.swarm_upgrade=false`, `e.use_int8=false`, `e.tail_permille=0` for all 3 arms (`base`, `cand`, `base`). (Non-`M5N_SPEC5_AB` `M5N_SWARM4_BENCH` also sets `low_options=0` for `base`/`turbo0`, vs `256u` for `q8`/`turbo`/`max`, lines 134–136.)
   - `canonical_row()` ([vj_m5n_engine.cpp#L1718-L1723](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L1718-L1723)) returns `(low_options & 256) && lanes>1 && !replay` → **`false`**.
2. **`M=1` bypasses `fast_m()` / `lane_step` completely:**
   - `record_rows()` ([vj_m5n_engine.cpp#L3844](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L3844)): `if (rows.size() == 1 && !canonical_row())` calls `record_step(rows[0].pos)` with `lane_step=false`, `trunk=false`, `fast_m()=false` ([vj_m5n_engine.cpp#L1725](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L1725)).
   - For `rows.size() >= 2`, `record_rows()` sets `lane_step=true`, `trunk=true`, `fast_m()=true` and runs `mixer_and_routed_fast()`.
3. **Real algorithmic/policy mismatch at `prefix=249984` (`M5N_FAST_ARENA` guard gap):**
   - `mixer_and_routed_merged()` (used by `M=1`) guards its stacked/coarse indexer (`index_reuse(b) || pos>=65536` → `coarse_scan`) under **`#ifdef M5N_FAST_ARENA`** ([vj_m5n_engine.cpp#L2965-L2980](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L2965-L2980)). Because `M5N_FAST_ARENA` is **undefined** in `M5N_SWARM4_BENCH`/`M5N_SPEC5_AB`, **`M=1` silently ignores `M5N_STACKED=1` (`index_mode==stacked`)** and executes full exact `s.k.idx_score` + `s.k.idx_select` on every attention layer with no `index_reuse`, no `coarse_scan`, no `packed_score`, no `stacked_select`, and no `block_remap`.
   - `mixer_and_routed_fast()` (used by `M>=2`) guards `index_reuse(b)` and `coarse_scan()` under **`#ifdef M5N_RADIX`** ([vj_m5n_engine.cpp#L2755-L2803](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L2755-L2803)), which **IS defined** in `M5N_SWARM4_BENCH`/`M5N_SPEC5_AB`. So `M>=2` runs alternate-layer index reuse + coarse/fine stacked selection (`packed_score` + `stacked_select` + `block_remap`).
   - Note also in `coarse_scan` ([vj_m5n_engine.cpp#L1564](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L1564), [#L1581-L1587](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L1581-L1587)): `use_slabs()`, `parallel_index()`, and `use_scalar_radix()` are all `false` when `M5N_FAST_ARENA` and `M5N_FAST_BENCH` are undefined, so `stacked_select` runs for `lane_step` (`M>=2`) at `cols<=32768`, not scalar `M=1`.
4. **Additional kernel-path differences across widths (`low_options=0`, `swarm_upgrade=false`, `use_int8=false`):**
   - `M=1`: `mixer_and_routed_merged()` (`s.k.mix`, `s.k.ar_mix`, `s.k.stage1`, `s.k.up`, `s.k.down`, `s.k.kv_append`/`s.k.attn_q`/`s.k.idx_prep`, `s.k.attn_chunk`/`s.k.attn_merge`), `record_argmax` with `fast=false` (quantizes FP32 `head_in` via `s.k.quant` → `s.fxq/fxd`).
   - `M=2..8`: `mixer_and_routed_fast()` (`write_mix_fast`, `ar_mix_fast`, `exchange_overlapped_fast` using `s.fuse8[0]`, `s.k.attn_chunk_lanes`/`s.k.attn_merge_lanes`, `record_argmax` with `fast=true` inline Q8 scales).
   - `M>=9`: same as `M=2..8`, plus `row_exchange()` is `true` (`golden_transport()` is `false`, `row8::use_rows(block, M, 30, false)` is `M>=9` in [vj_m5n_row_codec.hpp#L11-L13](file:///srv/dev/projects/m5n-fast/ops/kernels/m5n/vj_m5n_row_codec.hpp#L11-L13)), selecting `s.control_mix` / `s.control_down`, and `full_chunk` ([vj_m5n_engine.cpp#L2821-L2831](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L2821-L2831)) applies for `nh ∈ {5,6}`, `nchunk==16`, `M>=9`.
   - `M>=2` draft path (`draft_lanes`, [m5n_spec_engine.inc#L256-L310](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_spec_engine.inc#L256-L310)) also switches between `n=1`, `n>1`, and `n>=8` kernels (target logits are independent of draft proposals).

### Isolation breach vs legacy cross-width behavior

- **Classified as legacy cross-width dispatch behavior (not an isolation breach).**
  - No evidence of cross-lane KV, prompt, or state leakage: `cached_tokens == 249984` on every request, `c=1` stays on `lane=0` with `moved_steps=0` and `sparse_mixed_steps=0`, `restore()` resets all 10 slots and `thoughts.start(l,0,0)`, `clear_cells()` runs on each `variant`, and all 5 `C=10` `K=0` vs `K=2` pairs match bit-for-bit (`17666/17666` tokens).
  - **No rounding explanation is claimed** — we did not run an isolation experiment attributing which specific difference (exact vs stacked+reuse indexing vs kernel path) flipped each token at pos 10/21/27/31/36/137/259.

---

## 3. Review of `B/spec5/analyze.py` (and `integrity.py`)

Reviewed [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/spec5/analyze.py) (169 lines) and [integrity.py](file:///srv/dev-bulk/builds/m5n/fast/spec5/integrity.py) (27 lines):

1. **Baseline-failure misattribution / missing control-validity state:**
   - `paircmp(t, raw[control(t)])` (line 130) compares **all** `k>0` turns (`first`, `test`, `last`) directly against `first`'s `k=0` scalar baseline (`raw`).
   - It never compares `test` (`k=2`) directly against `first` (`k=2`) or `last` (`k=2`), and never reports separate `control_exact` vs `candidate_vs_base_k2`.
   - Because `first`'s `C=1` `K=0` vs `K=2` already fails, `errors` will also be populated for `trial='test'` (and `'last'`), making it easy to misattribute baseline `M=1` vs `M>=2` divergence to the QAT candidate.
   - `decision='KEEP' if ok and pass_speed else 'DROP'` (line 159) collapses an invalid unmodified control into `'DROP'` with no distinct `'INVALID'` status.
2. **Speed vs replay reference mismatch on `C=1`:**
   - `speed` (`prose1`, `code1`, `prose10`, `code10`, lines 150–157) compares `test` (`k=2`) against `first`/`last` (`k=2`) via `2*test/(first+last) - 1`, requiring both `vtps_pct >= 5` and `min_pct >= 5` across all 4 labels. That is internally `k=2`-vs-`k=2`, unlike `replay`/`errors` which compare `k=2`-vs-`k=0`.
3. **Unenforced / misleading fields:**
   - `answer_caps` (line 121) is saved in `decision.json` but **not** gated by `ok`/`eligible` (line 149). In the first control, 4 of 10 `think_mix` `C=10` requests hit the `n=732` length cap with `hidden=731, visible=0, ended='length'` in **both** turn 8 (`K=0`) and turn 18 (`K=2`), ids `[1, 3, 5, 9]`.
   - `assert q['draft_screen']==1` (line 120) validates the hardcoded JSON field `int(max_k > 0)` ([vj_m5n_engine.cpp#L4672](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L4672)), not actual per-step screen execution (likewise JSON `fast_m` is `int(e.fast_opt)`, always `0` here).
   - `health()` initially checks `vr < 126` (line 88), then `integrity.check_health` tightens it to `0 < hw['vr'] < 122` and `t['cool'][1] <= (116 if ... else 118)`. First control stays within `vr <= 118`.
   - `vtps` (line 42) subtracts 1 token when `ids[0] not in [tok.special['[THINK]'], tok.eos]` (correct for `direct` where token 0 comes from prefill; keeps `len(v)` unchanged for `answer`/`recall` starting with `[THINK]`).
   - `abs(q['decode_ms'] - (q['verify']+q['draft'])*q['rounds']) <= 0.15` (line 118) passes for all first-control responses. `host` is derived from `(wall - verify - draft)/rounds` and is unbounded by assertions.
   - `analyze.py` does not check `S4_DONE` completeness during `--live`; in normal mode it asserts `len(turns)==43`, unique `S4_COMPLETE 3 43`, exact `pair.plan` sequence, `len(recalled)==16`, `len(coverage)==12`, `len(raw)==10`, and `ordered` bitwise match of `firstW1`/`testW1`/`lastW1` (640 rows each).

---

## 4. Limitations

- Snapshot covers only the first unmodified control (`trial=first`, turns `0..20`); `test`, `last`, `health.jsonl` end-of-run checks, `post.ras`, `post.queue`, `ordered` W1 logit trace comparisons, and `cards released` were **not** waited on or audited.
- `B/spec5/live.log` is in progress and may continue appending.
- No GPU or isolation replay was run, so we do **not** claim whether the exact-vs-stacked+reuse indexer gap alone explains every divergence position (10/21/27/31/36/137/259), nor do we attribute any divergence to floating-point rounding.
- Did **not** invoke `bash "$B/verified-build"` because `$B/protect` appends to `$B/protected-checks.tsv` (violating read-only `$B` and "Never touch other lanes or ledgers"). Instead ran a read-only `sha256sum --quiet -c PROTECTED.sha256` directly (passed `1737/1737`).

---

## 5. Files and Verification

- Inspection script: [inspect_s5.py](file:///srv/dev-bulk/builds/m5n/fast/agents/s5raw/inspect_s5.py)
- Inspection log: [inspect.txt](file:///srv/dev-bulk/builds/m5n/fast/agents/s5raw/inspect.txt)
- Report: [RESULT.md](file:///srv/dev-bulk/builds/m5n/fast/agents/s5raw/RESULT.md)
- Read-only `PROTECTED.sha256` check: `1737/1737 OK` (exit 0).
- Source/evidence files inspected (read-only): `B/spec5/live.log`, `B/spec5/analyze.py`, `B/spec5/integrity.py`, `B/spec5/pair.plan`, `B/spec5/job`, `B/spec5/ab-build`, `B/spec5/readout-test.log`, `B/swarm4/host`, `P/tools/m5n/vj_m5n_engine.cpp`, `P/tools/m5n/m5n_swarm_bench.inc`, `P/tools/m5n/m5n_fast_bench.inc`, `P/tools/m5n/m5n_spec_engine.inc`, `P/tools/m5n/m5n_spec_replay.inc`, `P/tools/m5n/m5n_spec_readout.hpp`, `P/tools/m5n/m5n_concise.hpp`, `P/tools/m5n/m5n_concise.inc`, `P/tools/m5n/m5n_swarm_dispatch.hpp`, `P/tools/m5n/m5n_swarm_table.hpp`, `P/tools/m5n/m5n_wide_sched.hpp`, `P/tools/m5n/build_swarm_stage.sh`, `P/tools/m5n/build_engine.sh`, `P/ops/kernels/m5n/vj_m5n_row_codec.hpp`, `P/ops/kernels/m5n/vj_m5n_row_i8.hiph`.
