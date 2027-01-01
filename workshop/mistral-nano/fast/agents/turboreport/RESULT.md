# Independent CPU Turbo KL, Code Audit, and Route-Cut Report

Strictly offline CPU-only verification (`VJ_ALLOW_GPU=0`). All deliverables and logs were written under `/srv/dev-bulk/builds/m5n/fast/agents/turboreport`; `P=/srv/dev/projects/m5n-fast`, `B=/srv/dev-bulk/builds/m5n/fast`, and `R=/srv/dev-bulk/builds/m5n/release` were left read-only and unmodified (`PROTECTED.sha256` verified `1737/1737` after all runs; no `__pycache__` created).

---

## 1. Deliverables and Logs

- [RESULT.md](file:///srv/dev-bulk/builds/m5n/fast/agents/turboreport/RESULT.md) — this report.
- [verify_kl_independent.py](file:///srv/dev-bulk/builds/m5n/fast/agents/turboreport/verify_kl_independent.py) — standalone polling (`5s` interval) + independent NumPy `float64` full-vocab KL/top-1/`truth.i32`/recall verifier.
- [independent_kl_report.log](file:///srv/dev-bulk/builds/m5n/fast/agents/turboreport/independent_kl_report.log) & [independent_kl_report.json](file:///srv/dev-bulk/builds/m5n/fast/agents/turboreport/independent_kl_report.json) — independent verification output on `/srv/dev-bulk/builds/m5n/fast/cpukl/results`.
- [assess_initial.log](file:///srv/dev-bulk/builds/m5n/fast/agents/turboreport/assess_initial.log) & [assess_initial.json](file:///srv/dev-bulk/builds/m5n/fast/agents/turboreport/assess_initial.json) — first `B/agents/turbogate/assess.py` run (before `facts1047552.*.json` completed).
- [assess_final.log](file:///srv/dev-bulk/builds/m5n/fast/agents/turboreport/assess_final.log) & [assess_final.json](file:///srv/dev-bulk/builds/m5n/fast/agents/turboreport/assess_final.json) — final `B/agents/turbogate/assess.py` run after all `evaluate` outputs landed.
- [compute_routes_cuts.py](file:///srv/dev-bulk/builds/m5n/fast/agents/turboreport/compute_routes_cuts.py) — offline M=4/8/12 route-cut calculator comparing `B/agents/turbomass/turbomass_cli.py` against exact `fast_mass::tail` (`float32` weights + `double` accumulation).
- [routes_cuts_m4_m8_m12.log](file:///srv/dev-bulk/builds/m5n/fast/agents/turboreport/routes_cuts_m4_m8_m12.log) & [routes_cuts_m4_m8_m12.json](file:///srv/dev-bulk/builds/m5n/fast/agents/turboreport/routes_cuts_m4_m8_m12.json) — route-cut verification output.

---

## 2. Full-Vocabulary CPU Turbo KL and Recall Results

Assessed on real completed traces in `/srv/dev-bulk/builds/m5n/fast/cpukl/results/{0,50,80,100}.f32` (`640` positions = `4 x 160`, `262144` vocab) against saved exact-index D4 GPU reference (`/srv/dev-bulk/builds/m5n/fast/bench/249984-exact-scalar-d4.f32`) and unpruned CPU `0.f32`. Gate thresholds (`P/tools/m5n/teacher_gate.py` `passes_teacher(..., turbo=True, fast=True)`): `top1 >= 630/640` and `mean_KL <= 0.005`.

Both `B/agents/turbogate/assess.py` and independent `verify_kl_independent.py` produced identical metrics:

| Cap (permille) | Reference | Top-1 | Mean KL | Peak KL | Max Abs | Streams Top-1 `[L0,L1,L2,L3]` | Logit Gate | Legacy `truth.i32` Hits | Recall `249984` | Recall `1047552` |
|---:|---|---:|---:|---:|---:|---|---|---:|---|---|
| `0` | GPU D4 | `634/640` | `0.0023328632` | `0.212734269` | `6.38541961` | `[156, 158, 160, 160]` | **PASS** | `626/640` | **PASS** (`4/4` copies, `[3/3,3/3,3/3,3/3]`) | `INCOMPLETE` (`2/4` copies, `[3/3,3/3]`; lanes 3–4 not run by `evaluate.cpp`) |
| `50` | GPU D4 | `627/640` | `0.00336812023` | `0.199988393` | `7.6908412` | `[153, 155, 160, 159]` | **FAIL** | `626/640` | **PASS** (`4/4` copies, `[3/3,3/3,3/3,3/3]`) | `INCOMPLETE` (`2/4` copies, `[3/3,3/3]`) |
| `50` | CPU `cap=0` | `629/640` | `0.00221652271` | `0.169817408` | `7.03788328` | `[153, 157, 160, 159]` | **FAIL** | — | — | — |
| `80` | GPU D4 | `624/640` | `0.0076782705` | `0.262137215` | `9.6021626` | `[151, 156, 159, 158]` | **FAIL** | `625/640` | **PASS** (`4/4` copies, `[3/3,3/3,3/3,3/3]`) | `INCOMPLETE` (`2/4` copies, `[3/3,3/3]`) |
| `80` | CPU `cap=0` | `628/640` | `0.0058823314` | `0.164755074` | `9.18810201` | `[153, 158, 159, 158]` | **FAIL** | — | — | — |
| `100` | GPU D4 | `622/640` | `0.00858169389` | `0.480662497` | `8.01978064` | `[151, 156, 159, 156]` | **FAIL** | `626/640` | **PASS** (`4/4` copies, `[3/3,3/3,3/3,3/3]`) | `INCOMPLETE` (`2/4` copies, `[3/3,3/3]`) |
| `100` | CPU `cap=0` | `621/640` | `0.00672039243` | `0.172562885` | `8.2046206` | `[150, 156, 159, 156]` | **FAIL** | — | — | — |

Notes:
- Unpruned CPU `cap=0` passes the full-vocab GPU D4 logit gate (`634/640`, `mean_KL=0.002333 <= 0.005`).
- All three nonzero pruning caps (`50`, `80`, `100` permille, `min_k=6`) fail the `630/640` top-1 gate against both GPU D4 and CPU `cap=0`; `cap=80` and `cap=100` also exceed `mean_KL <= 0.005` against both references.
- On `facts249984.{0,50,80,100}.json`, all 4 lanes return `3/3` expected facts. On `facts1047552.{0,50,80,100}.json`, lanes 1–2 return `3/3` expected facts across all 4 caps, while lanes 3–4 are absent by construction in `B/cpukl/evaluate.cpp` (`c = n==249984 ? 4 : 2`).

---

## 3. Code Audit: Weight Renormalization & Causal History (`B/cpukl/{evaluate.cpp,forward.hpp}`)

Inspected `B/cpukl/evaluate.cpp`, `B/cpukl/forward.hpp`, `B/cpukl/net.hpp`, `B/cpukl/cpu.hpp`, `B/cpukl/attn.hpp`, `B/cpukl/selector.hpp`, and `P/tools/m5n/m5n_fast_mass.hpp`:

1. **Exact Weight Renormalization (`forward.hpp::moe` + `m5n_fast_mass.hpp::tail`)**:
   - `moe()` (`forward.hpp:83-91`) computes `ss[j] = sig(scores[i][j])`, ranks top-10 experts by `ss[j] + bias[j]` descending (smaller expert ID tie-break), computes `total = sum(ss[order[0..9]])`, and sets `rt.weight[u] = ss[order[u]] / total * 3.16f`.
   - `fast_mass::tail(rt.weight, b.cap[i])` (`m5n_fast_mass.hpp:9-27`) sorts slot indices `p[0..9]` descending by weight, sums `total` in `double`, iteratively drops the smallest remaining expert while `n > 6` and `(total - kept + w[p[n-1]]) * 1000. <= total * permille`, zeros `w[p[n]]`, and if `n != 10` rescales each kept weight by `float(w[p[j]] * (total / kept))`.
   - This preserves the exact original router mass (`3.16f`), enforces `min_k = 6`, leaves `cap = 0` untouched (`n = 10` when all weights > 0), skips zeroed weights when pushing `jobs[order[u]]` (`forward.hpp:91`), and accumulates `partial[i*10+u]` in fixed `u = 0..9` order (`forward.hpp:118-120`). Verified exact match against `turbomass_cli.py` on all three `.routes` files (`CLIMatch = True`).

2. **Causal History & Batch Isolation (`evaluate.cpp`, `forward.hpp`, `net.hpp`)**:
   - `attention()` (`forward.hpp:39-66`) stages `snap.plane` into `kv` / `ki`, appends each sequence `s`'s new tokens at `s.state->cursor`, copies `s`'s full dynamic prefix `xv` / `xi` into `kv + snap.n*400` / `ki + snap.n*68`, runs `select_cpu` over `[0, snap.n + count + j + 1)` with `assert(pos[2047] < snap.n + count + j + 1)`, and attends only to `pos[0..2047]`. On odd attention layers when `!exact` (`facts()`), `b.choice[i]` from the preceding even attention layer (`index % 2 == 0`) is reused for the same batch and causal bound `< snap.n + count + j + 1`.
   - `gdp()` (`net.hpp:127-177`) updates each sequence's 3-rank state `g[index]` and 4-tap conv1d ring buffer (`it >= t0 ? all[i-t0] : ring[(4+it-t0)*C0+ix]`) causally per sequence/head, and `forward()` (`forward.hpp:174`) advances `s.state->cursor += s.len` only after all 40 blocks complete.
   - `evaluate.cpp::quality()` (`7-40`) warms 4 distinct `History` states `warm[0..3]` with `quality.{1..4}.ids` (`cap = 0`, `exact = true`) to produce step-0 logits `y0`, then copies them into 16 distinct `History` instances `copy[0..15]` (`4 caps x 4 lanes`) so no two `Seq`s share a `History*`, feeds `truth[160*l .. 160*l+158]` (`159` tokens), and writes `0..159` logits atomically via `.tmp` + rename. (Prefix prefill for step 0 uses `cap = 0`.)
   - `evaluate.cpp::facts()` (`41-95`) warms `c` distinct `History` states (`c=4` for `249984`, `c=2` for `1047552`) with `cap=0, exact=false`, then speculatively drafts from `expected-{n}.txt` by resetting `work[i] = warm[l]` on every iteration and running full causal `forward` from `warm[l]`, verifying prefix determinism (`assert(r[j+1] == actual)`) and truncating at mismatch, EOS `2`, or length `32`.

---

## 4. Unique-Expert & Grouped Work-Item Cuts (`M = 4, 8, 12`, `min_k = 6`)

Computed from `/srv/dev-bulk/builds/m5n/fast/bench/249984-routes-w{1,2,3}-d3.routes` (`group_size = 4`, weight-ordered pruning) at all four caps `{0, 50, 80, 100}` permille. `by_m` matches `/srv/dev-bulk/builds/m5n/fast/wave-d3/unique.log` identically at caps `0, 50, 100`; note `249984-routes-w2-d3.routes` contains `2212` `M=8` records plus `28` `M=4` records (`2240` records / `17808` tokens total), so both `M=8 (by_m)` and `w2-d3 overall` are shown:

| Batch `M` (File) | Records / Tokens | Cap (permille) | Mean `k` | Base Unique | Kept Unique | Unique Cut | Base Grp4 | Kept Grp4 | Grp4 Cut | Edge Cut |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M4` (`w1-d3`) | `4452` / `17808` | `0` | `10.0000` | `157760` | `157760` | `0.00%` | `157760` | `157760` | `0.00%` | `0.00%` |
| `M4` (`w1-d3`) | `4452` / `17808` | `50` | `9.2871` | `157760` | `146614` | `7.07%` | `157760` | `146614` | `7.07%` | `7.13%` |
| `M4` (`w1-d3`) | `4452` / `17808` | `80` | `8.5891` | `157760` | `135925` | `13.84%` | `157760` | `135925` | `13.84%` | `14.11%` |
| `M4` (`w1-d3`) | `4452` / `17808` | `100` | `8.3088` | `157760` | `131596` | `16.58%` | `157760` | `131596` | `16.58%` | `16.91%` |
| `M8` (`w2-d3`, `by_m=8`) | `2212` / `17696` | `0` | `10.0000` | `126523` | `126523` | `0.00%` | `127651` | `127651` | `0.00%` | `0.00%` |
| `M8` (`w2-d3`, `by_m=8`) | `2212` / `17696` | `50` | `9.2866` | `126523` | `117435` | `7.18%` | `127651` | `118483` | `7.18%` | `7.13%` |
| `M8` (`w2-d3`, `by_m=8`) | `2212` / `17696` | `80` | `8.5889` | `126523` | `109229` | `13.67%` | `127651` | `110170` | `13.69%` | `14.11%` |
| `M8` (`w2-d3`, `by_m=8`) | `2212` / `17696` | `100` | `8.3083` | `126523` | `105801` | `16.38%` | `127651` | `106703` | `16.41%` | `16.92%` |
| `M8` (`w2-d3`, all `M=4,8`) | `2240` / `17808` | `0` | `10.0000` | `127598` | `127598` | `0.00%` | `128726` | `128726` | `0.00%` | `0.00%` |
| `M8` (`w2-d3`, all `M=4,8`) | `2240` / `17808` | `50` | `9.2871` | `127598` | `118443` | `7.17%` | `128726` | `119491` | `7.17%` | `7.13%` |
| `M8` (`w2-d3`, all `M=4,8`) | `2240` / `17808` | `80` | `8.5891` | `127598` | `110160` | `13.67%` | `128726` | `111101` | `13.69%` | `14.11%` |
| `M8` (`w2-d3`, all `M=4,8`) | `2240` / `17808` | `100` | `8.3088` | `127598` | `106706` | `16.37%` | `128726` | `107608` | `16.41%` | `16.91%` |
| `M12` (`w3-d3`) | `1484` / `17808` | `0` | `10.0000` | `110709` | `110709` | `0.00%` | `113987` | `113987` | `0.00%` | `0.00%` |
| `M12` (`w3-d3`) | `1484` / `17808` | `50` | `9.2871` | `110709` | `102696` | `7.24%` | `113987` | `105736` | `7.24%` | `7.13%` |
| `M12` (`w3-d3`) | `1484` / `17808` | `80` | `8.5891` | `110709` | `95734` | `13.53%` | `113987` | `98475` | `13.61%` | `14.11%` |
| `M12` (`w3-d3`) | `1484` / `17808` | `100` | `8.3088` | `110709` | `92777` | `16.20%` | `113987` | `95409` | `16.30%` | `16.91%` |

---

## 5. Verification Commands Run

1. `VJ_ALLOW_GPU=0 python3 -B /srv/dev-bulk/builds/m5n/fast/agents/turboreport/compute_routes_cuts.py | tee /srv/dev-bulk/builds/m5n/fast/agents/turboreport/routes_cuts_m4_m8_m12.log` -> exited `0` (`CLIMatch=True` for all 12 rows).
2. `VJ_ALLOW_GPU=0 python3 -B /srv/dev-bulk/builds/m5n/fast/agents/turboreport/verify_kl_independent.py | tee /srv/dev-bulk/builds/m5n/fast/agents/turboreport/independent_kl_report.log` -> exited `0` (`facts1047552 available after polling: True`).
3. `VJ_ALLOW_GPU=0 python3 -B /srv/dev-bulk/builds/m5n/fast/agents/turbogate/assess.py /srv/dev-bulk/builds/m5n/fast/cpukl/results --json /srv/dev-bulk/builds/m5n/fast/agents/turboreport/assess_final.json | tee /srv/dev-bulk/builds/m5n/fast/agents/turboreport/assess_final.log` -> `assess.py` reported `OVERALL: FAIL` (`cap=0: INCOMPLETE` due to `2/4` copies on `facts1047552.0.json`; `cap=50,80,100: FAIL` on logit gate).
4. `cd /srv/dev-bulk/builds/m5n/fast && sha256sum --quiet -c PROTECTED.sha256` -> exited `0` (`PROTECTED_OK=1737`).
