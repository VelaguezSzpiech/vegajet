# Track 2 Independent CPU Oracle & KL Audit (`cmass`)

Strictly offline (`VJ_ALLOW_GPU=0`), CPU-only, read-only over `P=/srv/dev/projects/m5n-fast`, `B=/srv/dev-bulk/builds/m5n/fast`, `R=/srv/dev-bulk/builds/m5n/release`, and `/srv/dev/projects/vegajet-spine`. Every compile and extraction ran via `bash "$B/verified-build" LABEL ...` (all final runs `1737/1737` `PROTECTED.sha256`).

**No inferred mixed-policy logits. No GPU or performance claims.**

---

## 1. Recomputed KL / top-1 (`kl_audit.py`, `kl_audit.log`, `kl_audit.json`)

All traces loaded via `teacher_gate.trace(path, 4)` (4 lanes × 160 steps, keyed by `lane*160 + step`, 262,144-vocab `float32`, KL computed in `float64` log-softmax).

**Note on `truth.i32`:** `249984-diff-scalar-w1.f32` disagrees with `B/bench/truth.i32` on 11/640 rows (`629/640`), and `249984-exact-scalar-d4.f32` on 17/640 (`623/640`), so `teacher_gate.compare` raises if passed `truth.i32`. `kl_audit.py` computes `top1_vs_ref` and `KL(ref || cand)` directly against the reference trace; verified exact match against `teacher_gate.compare(ref, cand, ref_argmax)` (`tgcheck`, `rc=0`).

### Primary: `B/cpukl/results/{0,80,100}.f32` (plus `50.f32`) vs `B/bench/249984-diff-scalar-w1.f32` (frozen Q8)

| `cap` (‰) | top-1 / 640 | mean KL | step-0 KL | decode KL (t≥1) | p95 KL | p99 KL | peak KL | max \|Δ\| | `KL≤0.012` | `turbo_fast` (≥630, ≤0.005) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| 0 | 627 / 640 | 0.003603 | 0.001949 | 0.003613 | 0.017949 | 0.045200 | 0.100939 | 8.460 | PASS | FAIL (top-1) |
| 50 *(extra)* | 625 / 640 | 0.004625 | 0.001949 | 0.004641 | 0.023217 | 0.044331 | 0.174785 | 9.723 | PASS | FAIL (top-1) |
| 80 | 623 / 640 | 0.008862 | 0.001949 | 0.008905 | 0.043761 | 0.106028 | 0.376297 | 10.566 | PASS | FAIL |
| 100 | 623 / 640 | 0.009605 | 0.001949 | 0.009653 | 0.048132 | 0.117372 | 0.291538 | 8.747 | PASS | FAIL |

Per-lane vs frozen Q8 (`249984-diff-scalar-w1.f32`):
- `cap=0`: L0 `154/160` (`0.004722`), L1 `156/160` (`0.003244`), L2 `159/160` (`0.003817`), L3 `158/160` (`0.002628`).
- `cap=80`: L0 `149/160` (`0.015315`, peak `0.3763` at `t=158`), L1 `158/160` (`0.007821`), L2 `160/160` (`0.004745`), L3 `156/160` (`0.007565`).
- `cap=100`: L0 `149/160` (`0.015111`, peak `0.2261` at `t=158`), L1 `158/160` (`0.010588`, peak `0.2915` at `t=1`), L2 `160/160` (`0.005182`), L3 `156/160` (`0.007540`).

### Cross-checks (reproduces `B/cpukl/quality.log`)
- `diff-scalar-w1` vs `exact-scalar-d4`: `624/640`, `mean_KL=0.003800`, `peak_KL=0.099019`, `max_abs=8.763`.
- vs `249984-exact-scalar-d4.f32`: `cap=0` `634/640` (`0.002333`), `cap=50` `627/640` (`0.003368`), `cap=80` `624/640` (`0.007678`), `cap=100` `622/640` (`0.008582`).
- vs `cpukl/results/0.f32`: `cap=50` `629/640` (`0.002217`), `cap=80` `628/640` (`0.005882`), `cap=100` `621/640` (`0.006720`).
- **Key caveat:** `cpukl/evaluate.cpp` uses `exact=true` attention and sets `cap=0` on step 0 (`y0`), applying `cap` only on `t=1..159`. Thus `cap=0` already has `mean_KL=0.003603` vs frozen Q8 due to CPU-vs-GPU numerical/attention differences.

---

## 2. Recall Audit (`recall_audit.py`, `recall_audit.log`) — **PASS**

- Decoded `B/cpukl/results/facts{249984,1047552}.{0,50,80,100}.json` with Tekken (`/srv/dev-bulk/builds/m5n/engine/work/tekken.json`) against `B/cpukl/expected-{249984,1047552}.txt` and `B/pi-fixture/manifest.json`:
  - `249984` (4 lanes): `4/4` exact token sequences including EOS (`2`), `12/12` 6-digit codes match manifest for all caps `0, 50, 80, 100`.
  - `1047552` (2 lanes): `2/2` exact token sequences including EOS (`2`), `6/6` 6-digit codes match manifest for all caps `0, 50, 80, 100`.
  - All 4 caps are byte-identical per checkpoint.
- Structural audit of `B/cpukl/evaluate.cpp` and `forward.hpp`:
  - `facts()` runs prefix at `cap=0` (`evaluate.cpp:48`), so token 0 of every answer is unpruned.
  - `facts()` runs decode/verify with `exact=false` (`evaluate.cpp:71`), so even attention layers use top-2048 `cpumass::select_cpu`.
  - The speculative verification loop (`evaluate.cpp:66`) asserts `r[j+1]==actual` on all prefix slots; because attention is causal and KV/recurrent state is identical, passing is equivalent to greedy decoding.
  - Scope caveat: only 8 content tokens + EOS per lane (48 non-first-token predictions total under `cap>0`).

---

## 3. `fast_mass::tail` CPU Tests (`test_fast_mass.cpp`, `test_fast_mass.log`) — **PASS**

Tested `P/tools/m5n/m5n_fast_mass.hpp` directly (`g++ -std=c++17 -O2 -Wall -Wextra`):
- **Exceptions (7/7 PASS):** all-zeros, `permille=1001`, `permille=9999` throw `"invalid expert mass"`; negative weight, NaN, +Inf, -Inf throw `"invalid expert weight"`.
- **Ties (PASS):** all-equal weights at `permille={0,99,100,199,200,299,300,399,400,500,1000}` give `n={10,10,9,9,8,8,7,7,6,6,6}`, keeping stable prefix indices and dropping tail slots. Exact binary unsorted tie (`5×0.625f + 5×0.125f`, `pm=100`) gives `n=7`, keeping `0,1,2,3,4,6,8` and dropping `5,7,9`. Decimal `0.1f` rounding case (`5×0.5f + 5×0.1f`, `pm=100`) correctly gives `n=8` (since `0.1f > 0.1` in IEEE 754 float32, `3×0.1f > 0.1×total`).
- **Zeros & `-0.0f` (PASS):** 2 zeros + 8 nonzeros at `pm=0` drops both zeros (`n=8`); 6 zeros + 4 nonzeros at `pm=1000` returns `n=6` (no div-by-zero, keeps exact sum); 9 zeros + 1 nonzero returns `n=6`; `-0.0f` is accepted (`-0.0f >= 0` in IEEE 754) and zeroed to `+0.0f` at `pm=0`.
- **Extreme range & `min6` (PASS):** `1e37f + 9×1.0f` keeps `w[0]=1e37f` (`n=6`); `1000 + 9×1e-4` at `pm=1000` enforces `n=6`. Note: `10×FLT_TRUE_MIN` at `pm=100` drops 1 slot (`n=9`) and `float(sub*(10/9))` rounds back to `sub`, so sum drops `1.401e-44 → 1.261e-44` (inherent float32 subnormal quantization).
- **Random fuzz (240,000 rows, 0 failures, `oracle_n_diff=0`):** 40,000 each of uniform, Dirichlet-exp (scaled 3.16), Zipf/log-uniform, sigmoid (scaled 3.16), quantized ties, and zero-injected rows across `permille={0,1,50,80,100,200,400,500,999,1000}`. Max relative sum error `5.847e-8`, max relative ratio error `1.159e-7`, max dropped-mass excess `0.000`.
- **Real routes (53,424 rows × 4 permilles, 0 failures, `oracle_n_diff=0`):** all 17,808 rows from each of `w=1,2,3` give identical histograms at `pm={0,50,80,100}`, max relative sum error `4.480e-8`, max ratio error `1.129e-7`.

---

## 4. Anchor-Exact Mask Savings vs Full Pruning (`routes_savings.py`, `routes_savings.log`, `routes_savings.json`)

Parsed `B/bench/249984-routes-w{1,2,3}-d3.routes` (`{step, layer, M}` header, `[M,10]` `uint32` IDs then `[M,10]` `float32` weights, row sums `[3.159999, 3.160001]`, 28 MoE layers, 17,808 token-layer rows each). Cross-width anchor rows (`lane*w + 0`) verified identical in IDs and weights across `w=1,2,3` at `(step=1, layer=3)`. Python `kept_hist` matches C++ `fast_mass::tail` exactly on all 17,808 rows for `p50/p80/p100`.

Note: `w=2` has `2212` `M=8` records (`79` full steps) plus `28` `M=4` records (tail step `t=159`). Table shows `M=8` full-width (`79` steps); `all_incl_t159` differs by ≤0.07 pp (in `routes_savings.log`).

| Width | Policy | orig U | full U | full U red | anchor-exact U | anchor-exact U red | full pair red | anchor-exact pair red | kept/row | mean drop mass | anchor overlap* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M4 (`w=1`) | `fast_mass_p50` | 35.44 | 32.93 | 7.07% | 35.44 | **0.00%** | 7.13% | 0.00% | 9.29 | 0.0215 | — |
| M4 (`w=1`) | `fast_mass_p80` | 35.44 | 30.53 | 13.84% | 35.44 | **0.00%** | 14.11% | 0.00% | 8.59 | 0.0565 | — |
| M4 (`w=1`) | `fast_mass_p100` | 35.44 | 29.56 | 16.58% | 35.44 | **0.00%** | 16.91% | 0.00% | 8.31 | 0.0694 | — |
| M4 (`w=1`) | `AcceptMoEBudget` default | 35.44 | 34.48 | 2.70% | 35.44 | **0.00%** | 2.67% | 0.00% | 9.73 | 0.0099 | — |
| M8 (`w=2`, full) | `fast_mass_p50` | 57.20 | 53.09 | 7.18% | 55.26 | **3.39%** | 7.13% | 3.54% | 9.29 | 0.0215 | 26.3% |
| M8 (`w=2`, full) | `fast_mass_p80` | 57.20 | 49.38 | 13.67% | 53.54 | **6.40%** | 14.11% | 7.03% | 8.59 | 0.0565 | 29.5% |
| M8 (`w=2`, full) | `fast_mass_p100` | 57.20 | 47.83 | 16.38% | 52.84 | **7.63%** | 16.92% | 8.43% | 8.31 | 0.0694 | 30.0% |
| M8 (`w=2`, full) | `AcceptMoEBudget` default | 57.20 | 55.51 | 2.94% | 56.36 | **1.47%** | 2.68% | 1.36% | 9.73 | 0.0100 | 16.0% |
| M12 (`w=3`) | `fast_mass_p50` | 74.60 | 69.20 | 7.24% | 71.09 | **4.71%** | 7.13% | 4.80% | 9.29 | 0.0215 | 23.1% |
| M12 (`w=3`) | `fast_mass_p80` | 74.60 | 64.51 | 13.53% | 68.12 | **8.69%** | 14.11% | 9.47% | 8.59 | 0.0565 | 26.9% |
| M12 (`w=3`) | `fast_mass_p100` | 74.60 | 62.52 | 16.20% | 66.88 | **10.35%** | 16.91% | 11.33% | 8.31 | 0.0694 | 27.2% |
| M12 (`w=3`) | `AcceptMoEBudget` default | 74.60 | 72.35 | 3.01% | 73.15 | **1.94%** | 2.67% | 1.77% | 9.73 | 0.0099 | 15.3% |

\*Fraction of expert instances dropped on verification rows (`j>0`) that remain in the layer union because an anchor row (`j=0`) still requires them. Anchor-exact retains **46.6–47.2%** of full union savings at M8 and **63.9–65.0%** at M12 (0% at M4 since every row is an anchor).

Diagnostic only (confidence gate disabled, `high_conf_top1_mass=0.0`, `tail_ratio_threshold=0.20`, `min_experts=2`): M12 full U red `16.75%`, anchor-exact `10.69%`, mean drop mass `0.0567`.

---

## 5. Comparison with `vegajet_spine.AcceptMoEBudget`

Read `/srv/dev/projects/vegajet-spine/vegajet_spine/bar0_int8_exchange.py` (`AcceptMoEBudget`, lines 87–136) and `tests/test_spine.py`:
- **Rule:** If `w_norm[0] >= high_conf_top1_mass` (default `0.45`), drop any expert at rank `j >= min_experts` (`2`) with `w_norm[j] < tail_ratio_threshold * w_norm[0]` (`0.20`); renormalize kept weights to sum `1.0`.
- **Why it barely fires on Nano:** Across all 17,808 real top-10 rows, normalized top-1 weight is `mean=0.2209`, `p95=0.4056`, `p99=0.6002`, `max=0.9600`; only **3.386%** of rows satisfy `top1 >= 0.45` (vs `test_spine.py`'s synthetic `[0.58, 0.22, ...]` top-6 fixture). Result: only **2.70–3.01%** full unique reduction (**0.00% / 1.47% / 1.94%** anchor-exact at M4/M8/M12).
- **Structural differences vs `fast_mass::tail`:**
  1. `AcceptMoEBudget` has **no cumulative dropped-mass bound** (can drop down to `min_experts=2`, losing >20% mass on peaked-but-heavy-tail rows; even `test_spine.py`'s assertion is `>= 0.78`), while `fast_mass::tail` enforces `min_experts=6` and cumulative dropped mass `<= permille/1000`.
  2. `AcceptMoEBudget` renormalizes to `1.0` and sorts descending (`argsort(-w)` without stable tie-breaking), whereas `fast_mass::tail` preserves original router scale (`3.16`), stable insertion-sort tie-breaking, and original slot accumulation order.

---

## 6. Anchor Self-Parity Risk

Keeping row 0 per lane (`j=0`) exact while pruning verification rows (`j>0`) **breaks speculative self-parity and width invariance**:
1. **Verify vs replay divergence:** A token evaluated at `j>0` (draft-verified) uses pruned MoE experts, whereas the same token evaluated at `j=0` (after a rejection or in scalar `M=1` decoding) uses all 10 experts. Its logits, argmax, KV cache, and GDP recurrent state differ by batch slot position.
2. **State contamination on accept:** When a draft token at `j>0` is accepted, its pruned-MoE KV/recurrent state is permanently committed and conditions all later exact-anchor tokens.
3. **Non-stationary mixed policy:** Effective output distribution depends on draft-acceptance alignment (`t mod w`), producing a history-dependent mixture that matches neither pure `cap=0` nor pure `cap={80,100}` teacher-forced traces. Pure traces cannot be interpolated to infer mixed-policy logits.
4. **No savings at M4 (`w=1`):** Every row is an anchor, so anchor-exact gives 0% savings there while still requiring row-mask branching if shared with M8/M12 kernels.

---

## 7. Files Written (all under `/srv/dev-bulk/builds/m5n/fast/agents/cmass`)

- `kl_audit.py`, `kl_audit.log`, `kl_audit.json` — recomputed KL/top-1 vs frozen Q8 + cross-checks
- `recall_audit.py`, `recall_audit.log` — decoded recall & structural audit of `cpukl`
- `test_fast_mass.cpp`, `test_fast_mass`, `test_fast_mass.log` — C++ unit, edge, 240k fuzz, and real-route tests
- `routes_savings.py`, `routes_savings.log`, `routes_savings.json` — M4/M8/M12 full vs anchor-exact savings and `AcceptMoEBudget` comparison
- `RESULT.md` — this summary

Verification labels logged in `B/protected-checks.tsv` (all `1737/1737`, `rc=0`): `cmass-tail`, `cmass-recall`, `cmass-routes-v2`, `cmass-kl`, `cmass-kl-tgcheck`.
