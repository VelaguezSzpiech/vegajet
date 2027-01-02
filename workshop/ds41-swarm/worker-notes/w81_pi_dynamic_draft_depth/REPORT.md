# W81 — Confidence-Gated Dynamic Draft Depth for DSpark (`K=2..5`, `M=3..6`)

**Scope / compliance.** Strictly offline CPU work (`g++ 13.3`, CMake/Ninja, Python/shell inspection). No
`/dev/kfd`, no GPU queue, and `/srv/dev-bulk/vj-ds41-swarm/repo` was not modified. All work was staged in
`/srv/dev-bulk/vj-ds41-swarm/w81_pi_dynamic_draft_depth/work/`; logs are in `logs/`. Deliverable patch:
`dynamic_draft_depth.patch` (10 files, 396 insertions / 31 deletions) and it passes
`git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check` with **rc=0**.

---

## 1. Audit findings

| Piece | Finding |
|---|---|
| `vj_dspark_confidence_batch` (`ops/kernels/vj_dspark_boundary.hiph`) | One workgroup sums `fmaf(x_j, w_j, acc)` over `a.cols` and writes **one raw FP32 confidence logit** to `ptr3[0]` per draft slot. It is a learned dot product, **not** a probability, **not** a softmax and **not** a vocabulary probability. |
| Host conversion (`core/spec_cascade.cpp`) | `dspark_confidence_probability(conf)` applies the stable **sigmoid** `p_i = sigmoid(conf_i)`: `1/(1+exp(-x))` for `x>=0`, `exp(x)/(1+exp(x))` for `x<0`; non-finite => `0`. |
| Cumulative gate (`dspark_confidence_keep_logits/probs`) | `S_i = prod_{j=0..i} p_j`; keep slots while `S_i >= p_min`; cut at the first slot with `S_i < p_min`; `K = clamp(result, K_min, min(available, K_max))`. `K_max=5` (DSpark block size 5) => `M=K+1<=6`. |
| Existing `VEGAJET_DSPARK_P_MIN` | Already wired in `vm_engine.cpp`: the DSpark readback packs `[anchor, ids, confidence logits]`; host converts to `draft_probs[]` and truncates `K` **before** `step_batch`. It was **opt-in** (`p_min=0` default) with `min_keep=1`, no dynamic-depth toggle, and no confidence statistics in `dspark_prof`. |
| `AdaptiveSuffixGovernor` | Separate prose guard for the CPU suffix cascade (`SUFFIX_ONLY` vs `NEURAL_DRAFTER`, rolling acceptance floor + backoff/probe). It does not cap DSpark neural draft width; both now compose losslessly. |
| `kept_K` / `dspark_prof` | `dsp.histogram[K]` already prints `kept_K={...}`, `candidates`, `kept`, `first_matches`, `accepted`. It had no mean confidence / survival / truncation counters. |
| `cli/bench.cpp` | Already had `--dspark-p-min P`. It only called `setenv` when `P>0`, so explicit `--dspark-p-min 0` could not override a promoted default. Fixed to track the explicit flag and write `"0"` too. |

### Exact confidence formula

For draft slot `i` (raw confidence-head output `c_i`, float32 dot product):

```
p_i = sigmoid(c_i) = 1 / (1 + exp(-c_i))                 (host FP64 stable sigmoid)
S_i = prod_{j=0..i} p_j                                   (cumulative survival)
K   = min(max(floor_at_first_i_where_S_i < p_min, K_min), min(K_available, 5))
M   = K + 1   (verify rows incl. the committed root)
```

If `p_min <= 0` or `VJ_DS41_DSPARK_DYN_DEPTH=0`, no confidence truncation is applied (`K = min(K_available, 5)`).

---

## 2. Wiring

### Env knobs (explicit env always wins; promoted defaults use `setenv(...,0)`)

| Env | Meaning / default |
|---|---|
| `VJ_DS41_DSPARK_DYN_DEPTH` | `1` enables confidence-gated dynamic depth. **Default ON when `VJ_DS41_DSPARK=1`** (both in `apply_ds41_promoted_defaults()` and as a fallback inside `dspark_confidence_from_env`). Explicit `0` is a hard kill switch: it forces `p_min=0` even if a promoted/default `VEGAJET_DSPARK_P_MIN` is present. |
| `VJ_DS41_DSPARK_K_MIN` | Floor `K_min` (`1..5`, clamped to `max_keep`). **Default `2`** when dynamic depth is active (`M>=3`); legacy explicit-`p_min` callers without dynamic depth keep `K_min=1`. Invalid values are ignored and reported via the config note. |
| `VEGAJET_DSPARK_P_MIN` | Cumulative survival floor `(0,1]`; `0/off/empty` disables. **Default `0.20`** when dynamic depth is active. Also `--dspark-p-min P` on `vegajet bench/run`; explicit `--dspark-p-min 0` now disables even under promoted defaults. |

`core/ds41_defaults.hpp`: when `VJ_DS41_DSPARK=1`, promotes `VJ_DS41_DSPARK_DYN_DEPTH=1`,
`VJ_DS41_DSPARK_K_MIN=2`, `VEGAJET_DSPARK_P_MIN=0.20` (explicit env including `0` still wins). `VJ_DS41_NO_DEFAULTS=1`,
`--raw`, `--spec off` leave all new defaults unset.

### Engine behavior (`core/vm_engine.cpp`, `core/vm_engine.hpp`)

- DSpark proposal path already reads the confidence logits whenever `p_min>0` (no extra GPU work; the confidence
  batch kernel already runs at `0.016 ms`). Host converts each slot to `p_i`, accumulates the cumulative survival,
  and truncates `dd` to `K` **before verification**. No change to target greedy verification.
- Conservative DLoop guard: if confidence truncation cut `K` down to the DLoop width (3), skip the DLoop extension
  attempt for that cycle (`!dspark_conf_cut`), so dynamic depth cannot accidentally arm DLoop from a truncated tail.
- Suffix extension / splice still append only after the neural prefix and within the verify row budget; greedy
  verification stays bit-exact/lossless: a shorter verified draft prefix commits the same greedy token stream.
- Startup log now prints `K=K_min..5 (M=K_min+1..6), cumulative dyn_depth=0/1`:
  `[vegajet] dspark confidence schedule: p_min=0.20 K=2..5 (M=3..6), cumulative dyn_depth=1`.
- `dspark_prof` now logs calibration fields alongside `kept_K={...}`:
  - `mean_conf=` mean per-slot `p_i = sigmoid(conf_i)` across all read slots,
  - `mean_surv=` mean cumulative survival `prod(p_j)` at the kept prefix `K`,
  - `conf_steps=`, `conf_samples=`, `truncated=` (cycles where confidence reduced `K`).
  Example from CPU e2e:
  `kept_K={ 2:4 } mean_conf=0.567 mean_surv=0.193 conf_steps=4 conf_samples=12 truncated=4`
  and high-confidence
  `kept_K={ 5:2 } mean_conf=0.982 mean_surv=0.913 conf_steps=2 conf_samples=10 truncated=0`.

### Files changed

- `core/spec_cascade.{hpp,cpp}`: env names/default constants, `DsparkConfidenceConfig::dyn_depth`, env parsing
  (`VJ_DS41_DSPARK_DYN_DEPTH`, `VJ_DS41_DSPARK_K_MIN`, `VEGAJET_DSPARK_P_MIN`), defaults/kill-switch semantics.
- `core/ds41_defaults.hpp`: promoted defaults under `VJ_DS41_DSPARK=1`.
- `core/vm_engine.{hpp,cpp}`: confidence stats in `DsparkProfile`, startup log, DLoop guard, `dspark_prof` fields.
- `cli/bench.cpp`: explicit `--dspark-p-min 0` support (and preserve explicit non-zero behavior).
- `release/docs/CLI_REFERENCE.md`: knob documentation.
- `tests/test_spec_cascade.cpp`, `tests/test_ds41_defaults.cpp`, `tests/test_ds41_dspark_e2e.cpp`: tests below.

---

## 3. Calibration & recommended live 40L A/B sweep

`vj_dspark_confidence_batch` emits raw logits; only the host sigmoid makes probabilities. A live log
(`post_reboot_results_.../S3Z_dspark_pmin55_cascade_chat_160_live.log`) with `p_min=0.55` collapsed
`kept_K={1:92, 2:5, 3:1}`. That confirms the real confidence head's per-slot `p_i` is usually well below
0.55 (so 0.55 truncates almost everything to `K=1`, ignoring the accepted first token mechanics), while
`p_min=0` drafts `K=5` almost always on `P_RAW`. The useful prose-tail range is therefore **0.05–0.30**,
centered on **0.20**:

- `K=5` survival threshold at `p_min=0.20`: a uniform per-slot `p_i >= 0.20^(1/5) = 0.725` keeps all 5 slots;
  high-confidence code (`p_i~0.95`) has `S_5~0.77` and always keeps `K=5`.
- `K=2` floor (`M=3`): `S_1 = p_0 p_1 < 0.20` cuts tail once first two slots are weak (e.g. `0.55*0.35=0.1925`
  => `K=2`), saving the `+4.0 ms` MoE verify tax of `M=6` vs `M=2` (`+2.6 ms` vs `M=4` per measured
  `M=6 26.24 ms / M=5 24.57 / M=4 22.21 / M=2 19.59`).
- Recommended default: **`VJ_DS41_DSPARK_DYN_DEPTH=1`, `VJ_DS41_DSPARK_K_MIN=2`, `VEGAJET_DSPARK_P_MIN=0.20`**
  (promoted automatically by `VJ_DS41_DSPARK=1`).

Suggested live 40L same-recipe A/B (both `P_RAW` general prose and `P_CODE` fresh C++20, with `VJ_SPEC_PROF=1`,
`VJ_DS41_DSPARK_TRACE` only for short diagnostic samples, and `output_sha256` / token IDs checked against Raw
`M=1` and against `VJ_DS41_DSPARK_DYN_DEPTH=0`):

1. **Baseline / control:** `VJ_DS41_DSPARK_DYN_DEPTH=0` (full `K=5, M=6`, identical to old path).
2. **p_min sweep at `K_min=2`:** `VEGAJET_DSPARK_P_MIN` = `0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.55`.
   Record `kept_K`, `mean_conf`, `mean_surv`, `truncated`, `accepted`, `spec_accepted`, `mean_accept`,
   `dspark_prof total/submission`, and `spec_prof verify ms/step`.
3. **Floor check:** repeat the best 3 `p_min` values with `VJ_DS41_DSPARK_K_MIN=3` (and optionally `2`) to see
   whether `M=3` is profitable on prose or whether `K_min=3 (M=4)` is the Pareto point.
4. **Expected outcome:** `P_RAW` should shift `kept_K` from almost all `5` toward `2..3` with `mean_surv` near
   `0.15–0.30`, reducing verify ms/step toward `~21–23 ms` instead of `26.24 ms`; `P_CODE` high-confidence
   stretches should stay `kept_K=5` and keep `E≈3.5`. If `VEGAJET_DSPARK_P_MIN=0.55` still collapses everything
   to `K=2`/`K=1` on your live head, the head's calibrated range is lower; inspect `mean_conf` to pick the
   knee (target roughly 30–50% of prose cycles truncated while code cycles stay `K=5`).

---

## 4. CPU tests / evidence

Built CPU-only in the staged tree (`work/build-cpu`, `-DVEGAJET_CPU_ONLY=ON -DCMAKE_BUILD_TYPE=Release
-DCMAKE_CXX_FLAGS=-ffp-contract=off`):

- `test_spec_cascade`: **PASS** — `all 2685 checks passed` (`logs/test_spec_cascade.log`). New checks cover
  raw-logit→sigmoid→cumulative formula, prose tail cut (`K=2`), high-confidence `K=5`, mid-confidence sweep
  (`p_min .45/.30/.20` => `K=2/4/5`), `K_min=2/3` floor + available-slot clamp, env default-on under
  `VJ_DS41_DSPARK=1`, explicit overrides/invalid values, kill switch, and a lossless greedy simulation showing
  low/high/kill modes emit the exact same target stream.
- `test_ds41_defaults`: new assertions for promoted DSpark dynamic-depth defaults (`DYN_DEPTH=1`, `K_MIN=2`,
  `P_MIN=0.20`), explicit-env precedence, and `NO_DEFAULTS` all pass (`logs/test_ds41_defaults_isolated_pass.log`).
  **Shared-tree note:** at the time of staging, the live shared tree had an unrelated pre-existing mismatch:
  `core/ds41_defaults.hpp` sets `VJ_DS41_FAST_PREFILL=0` while two pre-existing assertions in
  `tests/test_ds41_defaults.cpp` expect `"1"`. A raw run reports only those two existing lines; with that
  unrelated line isolated to `"1"` in a temporary header copy (not part of this patch), the full test passes
  (`test_ds41_defaults: promoted toggles + zero-flag serve defaults PASS`).
- `test_ds41_dspark_e2e` (no-arg full run + shortlist run): **PASS** (`logs/test_ds41_dspark_e2e*.log`). The
  new `Ds41PrefillSafetyTest::dyn_scenario/dyn_depth` drives the real `VmEngine::generate` + `DsparkMock`:
  - default ON under `VJ_DS41_DSPARK=1`: high-confidence logits keep `full_k = min(slots,5)` (5 on the 5-slot
    path / `M=6`), low-confidence prose tail cuts to `K=2 (M=3)`, `histogram[expect_k] == submissions`,
    `conf_truncated == submissions`;
  - `VJ_DS41_DSPARK_K_MIN=3`: all-tail confidence keeps `K=3 (M=4)` floor;
  - `VJ_DS41_DSPARK_DYN_DEPTH=0`: restores full `K=5` even with `VEGAJET_DSPARK_P_MIN=0.20` present;
  - all four modes commit the **exact same 13-token stream** (`high == low == floor3 == killed`, starting 5103);
  - `dspark_prof` exposes `mean_conf`, `mean_surv`, `conf_steps`, `conf_samples`, `truncated`, `kept_K`.
- `cli/bench.cpp` object compiles cleanly (`logs`/ninja build).
- `git apply --check dynamic_draft_depth.patch` against `/srv/dev-bulk/vj-ds41-swarm/repo`: **rc=0**.

No live GPU/thermal measurement was performed by this offline worker; the p_min/K_min sweep above is the queued
live A/B to confirm `P_RAW` tail savings and `P_CODE` full-width retention with identical `output_sha256`.
