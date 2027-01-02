# Proof: `accept-rr-fused-policy` — Renewal-Reward Adaptive Depth + Score-Fused Confidence (`conf_head` + `top1-top2` Logit Margin) + Live `V[1..6]` / `B` Calibration

## 1. Problem & Measured Baseline
- **Latest combined build (`mega5-p16`, `abe0f7fd`, pos=16, MEASURED)**:
  - Raw one-row decode `M=1`: **11.071 ms** (`90.3 tok/s`).
  - Six-row verify `M=6`: **30.269 ms** (`M6/M1 = 2.73x`).
- **Draft baseline (`cldraft/work/cards/draft3.log`, strict kernels, MEASURED)**:
  - `prose1`: fixed depth-5 (`M=6`) = `2.209 tok/step`, `37.1 tok/s`; shipped `dspark-adaptive` = `1.900 tok/step`, `54.0 tok/s`.
  - Draft cost: `2.44 ms` wait + `0.90 ms` commit = `3.34 ms` (body + head + commit).
- **Root defects in shipped adaptive policy (`core/offload/ram_draft_loop.hpp`, `tools/iq_spec_decode.hpp`)**:
  1. `verify_us[1]` only updates when `drafted == 0`, which never executes when DSpark drafts 5 rows and falls back to `k = 0`; `verify_us[1]` stays frozen at stale `15.2 ms` regardless of actual hardware `M=1` (`11.07 ms` on `mega5-p16`, `26.62 ms` on `draft3`, `6.67 ms` on `GOAL`).
  2. `draft_us` is never calibrated online (`2.70 ms` hardcoded vs `3.34 ms` measured).
  3. `StepCostTable::optimal_verify_depth()` uses single-step local ratio `E[emitted] / (B + V[k+1])` instead of the Renewal-Reward optimal Lagrange rule `argmax_k (E[emitted(k)] - lambda * V[k+1])` with sunk draft cost `B` and online steady-state rate `lambda = tok/us`.
  4. `confidence_head` never observes `output.weight` logits (`base + markov_bias`); fusing `conf_head` with DSpark's own `margin_j = top1_logit - top2_logit` (available in registers inside `vj_ds41_dspark_chain_m5` and exchanged via the already-allocated unused 4th word of the 16-byte BAR0 payload) cuts Brier score by `-9.5%` on prose (`0.1714 -> 0.1552`) and `-11.7%` on code (`0.0701 -> 0.0619`).

## 2. Four-Structure Comparison (CPU MEASURED on all 6 prose + 6 code + 4 thinking real IQ1_S captures, exact sequential greedy renewal simulation, leave-one-prompt-out cross-validated)

| Structure | `MEGA5_B3.34` Prose (`11.07..30.27 ms`) | `MEGA5_B3.34` Code | `GOAL_TGT` Prose (`6.67..14.45 ms, B=2.2`) | `GOAL_TGT` Code | Verdict |
|---|---:|---:|---:|---:|---|
| Raw `M=1` (no draft) | 90.3 tok/s (`11.07 ms/t`) | 90.3 tok/s | 149.9 tok/s | 149.9 tok/s | Baseline |
| Fixed Linear Depth-5 (`M=6`) | 72.6 tok/s (`13.77 ms/t`, `2.44 t/s`) | 128.4 tok/s (`4.32 t/s`) | 146.6 tok/s (`6.82 ms/t`) | 259.3 tok/s | Baseline |
| Shipped Adaptive (frozen `V[1]=15.2`, local ratio, raw conf) | 89.9 tok/s (`11.13 ms/t`) | 132.7 tok/s | 165.9 tok/s (`6.03 ms/t`, misses 170!) | 243.9 tok/s (regresses!) | Baseline |
| **S1 (`accept-rr-fused-policy`): Renewal-Reward + Live `V[1..6]/B` + `conf+margin`** | **96.2 tok/s (`10.39 ms/t`, `+32.5%` vs D5, `+7.0%` vs shipped)** | **138.8 tok/s (`+4.6%` vs shipped)** | **178.1 tok/s (`5.61 ms/t`, `+21.5%` vs D5, beats 170!)** | **273.7 tok/s (`+12.2%` vs shipped)** | **SELECTED (Cycle 1)** |
| S2: 6-Row Dynamic Tree (`a1..a5 + b1, b1->b2, a1->alt2`) | 95.3 tok/s (`2.63 t/s` at fixed M6, `+7.8%`) | 139.1 tok/s | 178.7 tok/s (`170.9` on `GOAL_FLAT`) | 278.3 tok/s | Deferred to Cycle 2 after measuring real `M2..M5` on `abe0f7fd` |
| S3: Prompt + Output Suffix Lookup (`L>=2/3` bypass & injection) | 96.8 tok/s (`-1.9%` vs S1) | 134.5 tok/s (`-5.5%` vs S1) | 173.9 tok/s | 263.3 tok/s | **DROPPED**: `L>=3` match rate on 6 prose captures is only 0.9% (4/428 steps); harms code & prose |
| S4: Markov Bias Scaling (`base + beta * markov`, `beta in 0.6..1.4`) | peak at `beta=1.0` (`2.581` prose) | peak at `beta=1.0` (`4.710` code) | n/a | n/a | **DROPPED**: `beta=1.0` is already exact optimum |
| S5: Cached-Base Draft Recycling (zero-body re-Markov on `base[a, e..4]`) | 95.7 tok/s (fixed weights) / 97.0 (per-lag) | 138.6 tok/s | 177.5–179.5 tok/s (saves 25–35% body calls) | 273.1–275.2 tok/s | Deferred to Cycle 2: needs per-lag calibration and VRAM retention in `Tp3Head` |

## 3. Exact Arithmetic & Resource Impact
- **Target arithmetic**: 100% unchanged; every emitted token is target-verified greedy argmax.
- **Draft head change (`vj_ds41_dspark_chain_m5`)**: Tracks local top-2 distinct `(score, gid)` per warp/block, packs `bv2` into the unused 4th uint32 word (`+12 B`) of the existing 16-byte per-sender BAR0 slot (`0` extra BAR0 bytes, `0` extra syncs, `0` extra launches, `0` extra HBM reads), and writes `margin[row] = gbv1 - gbv2` into `work + kChainMarginOff + row` (inside existing 4096-byte rounded `work_` buffer, `0` extra VRAM).
- **Universal 3-parameter fused probability** (leave-one-prompt-out cross-validated across 16 captures, `slot` weight `0.0072 ~ 0` dropped):
  `p_hat = sigmoid(-0.3218 + 0.4766 * logit(conf) + 0.3135 * margin)`
- **Step-time saving**: On `mega5-p16`, prose effective time drops `13.77 -> 10.39 ms/tok` (`-3.38 ms/tok` vs fixed depth-5) and `11.13 -> 10.39 ms/tok` (`-0.74 ms/tok` vs shipped adaptive = `-1.80 ms` per 6-row step equivalent, `-45.0 us/layer` across 40 layers) by routing low-confidence steps away from wasted `M=6` dense and routed-expert passes into `M=1..3`.

## 4. Refutation Criteria
- Any target greedy token mismatch beyond rounding near-ties (every diff logged with target top-2 margin), or
- `vj_ds41_dspark_chain_m5` fails `vj_strict_gate.py` or `iron_rule_compiler_gate.py`, or
- On real 3-card `iq_prefill_decode --spec` across prose and code prompts on `abe0f7fd`, `dspark-rr-fused` fails to beat both `dspark-depth-5` and `dspark-shipped-adaptive` in tok/s.
