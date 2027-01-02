# Iron Rule Proof: `iq-gu-hybrid-m6` — Live Whole-Step M=1 & Hybrid 6-Row IQ1_S Gate+Up Dispatch

## 1. Root Cause Found in Live Whole-Step Path (Explaining UPDATE 71)

In commit `9bce8650` (merged as `49ac82fb`), the Card-1-verified stationary-activation IQ1_S one-row
Gate+Up kernel `vj_ds41_iq1m_gu_row1_m6_f32_iq1s` (`40.16 us` vs `63.41 us` baseline on 6 slots,
`-23.25 us`, `relL2 = 2.348e-7` clamp=0 / `4.344e-7` clamp=7, `experts/work/cards/row1_v4d.log`)
was wired into `FlowM6Dispatch::enqueue_rank_routed` (`core/ds41_iq1m_flow_m6.hpp`) and
`KfdTp3Backend::flow_m6_ffn_enqueue_routed` (`core/ds41_iq1m_kfd_backend.cpp`), which is exercised
by `iq_flow_m6_probe`.

However, the live whole-step engine (`tools/iq_prefill_decode.cpp` -> `PrefillEngine::step` ->
`PrefillKfd::M6Verify::ffn_flow_m6` in `core/ds41_iq1m_prefill_m6.hpp` -> `m6::M6FfnStep::enqueue_routed_mode`
in `core/ds41_iq1m_m6_step.hpp`) did **not** call `flow_m6_ffn_enqueue_routed` and hardcoded
`block = 256` inside its `launch` lambda, so `vj_ds41_iq1m_gu_row1_m6_f32_iq1s` was **never
executed** during the UPDATE 71 whole-step benchmark (`15.31 ms` vs `15.14 ms` base — identical
kernels running in both arms).

## 2. Structural Win: Live M=1 + Hybrid Six-Row Singleton Split (UPDATE 68)

`M6Phase` (`core/ds41_iq1m_m6_step.hpp`) already partitions deduplicated routed tasks into two
contiguous ranges per rank:
- `tasks[0 .. n_shared - 1]`: experts hit by `m_rows >= 2` tokens (sorted descending `6..2`, typical `8` of `22` unique experts for 36 `(row, expert)` pairs).
- `tasks[n_shared .. n_tasks - 1]`: experts hit by `m_rows == 1` token (singletons, typical `14` of `22` unique experts = `63.6%`), where each `IqM6Task` already carries its own `tok_idx[0]` and `ea_base`.

`vj_ds41_iq1m_gu_row1_m6_f32_iq1s` already reads `tok = td->tok_idx[0]` and `ea_slot = td->ea_base`
with full 64-bit `x_row_va = a.x_f32 + uint64_t(tok) * a.x_stride_elems * 4u` addressing (verified in
disassembly of `hs-ship/vj_ds41_iq1m_gu_row1_m6_f32_iq1s.hsaco` and multi-token CPU ASan test).

Routing:
1. **`m == 1` (`PureM6` and `OneRowM1`)**: ALL active tasks have `m_rows == 1`. Dispatch ONE
   `vj_ds41_iq1m_gu_row1_m6_f32_iq1s` (`block = 320`, `room = 180` WGs -> `rpg = 26`, `180` WGs =
   `3.0/CU` for 6 slots).
   - Whole-step impact at `m == 1`: **`-23.25 us` x `14` IQ1_S layers = `-325.5 us/tok`** (plus
     zero silent fallback: `KfdTp3Backend::enable_flow_m6` already enforces `gu_row1_iq1s` under
     `--no-fallback`).
2. **`m > 1` (Hybrid 6-row, `VJ_FLOW_GU_HYBRID != "0"`)**:
   - If `n_shared == 0` (e.g. cold phase with only singletons): ONE launch of `gu_row1_m6_f32_iq1s`
     on all `n_tasks` (zero extra launch).
   - If `n_shared > 0 && n_single >= 2`:
     - Launch `gu_m6_f32_iq1s` on `tasks[0 .. n_shared - 1]` (`gy = n_shared`, `block = 256`).
     - Launch `gu_row1_m6_f32_iq1s` on `tasks[n_shared .. n_tasks - 1]` (`gy = n_single`,
       `block = 320`, `room = 180` WGs -> `rpg = 64`, `168` WGs = `2.8/CU` for 14 singletons).
     - Unified `down_m6_f32_<down_type>` consumes all `n_tasks` unchanged.
   - If `n_shared > 0 && n_single <= 1`: keep single `gu_m6_f32_iq1s` launch so we never pay a
     second launch for a single expert.

## 3. Budget & Iron Rule Forecast

| Workload (IQ1_S Gate+Up) | Baseline `gu_m6` | Candidate (`gu_row1` / Hybrid) | Delta / layer | 14 IQ1_S layers |
|---|---|---|---|---|
| **M=1** (6 singletons) | `63.41 us` (MEASURED) | `40.16 us` (MEASURED) | **`-23.25 us`** | **`-325.5 us/tok`** |
| **M=6** (22 experts: 8 shared + 14 singletons) | `242 us` (MEASURED; ~148 us on 14 singletons) | `~188 us` (~94 us shared + ~94 us on 14 singletons) | **`-54.0 us`** (FORECAST) | **`-756.0 us/step`** |

- **Status of Q1_0 (24 layers, `larger_done`)**: `vj_ds41_iq1m_gu_row1_q1` is already built and
  measured at `22.80 us` cold vs `33.01 us` baseline (`experts/work/cards/q1_row1_v2b.log`, `-10.21 us`
  cold); the `s_nop 1` DPP->`readlane` fix and `NPL=8` zero-inner-loop mode pass CPU ASan/UBSan
  (`rel = 2.19e-7`) and all 3 HSACO gates (`32 VGPR`, `3544 B`), waiting only on UPDATE 71 card
  recovery for GPU exactness verification before wiring Q1_0 into this exact same hybrid dispatch path.

## 4. Iron Rule Verification

```
iron-rule ram-prove --model ds41_iq1m_tp3 --proposal p.json
status=PROVED, baseline_us=8474.64, forecast_us=8348.64, gain_us=126.00 us/tok (-756.0 us / 6-row step)
```

## 5. Refutation Criteria

Refuted if hybrid 6-row IQ1_S `relL2 >= 1e-6` vs pure `gu_m6` reference, any unit/CPU/gate test
fails, or same-card A/B measured saving on `22x36` (`8` shared + `14` singletons) is `< 30 us/layer`.

## 6. Card Result (2026-12-24, Card 2, `experts/work/cards/hybrid1.log`)

- **Verification**: hybrid (gu_m6 7 shared + gu_row1 14 singletons) vs pure gu_m6 (21 tasks, same task/slot layout) `rel = 2.910e-07` PASS.
- **Timing** (inter=768, 150 ms rests, A/B/A/B/A medians):
  - pure gu_m6 (21 tasks, 36 rows): **228.49 us** (228.45 / 228.49 / 228.48)
  - hybrid: **213.34 us** = gu_m6 7 shared/22 rows **117.79 us** + gu_row1 14 singletons **89.56 us**
  - **MEASURED saving: 15.15 us/layer = 212.1 us/step (14 IQ1_S layers) = 35.35 us/tok.**
- **Forecast 54 us/layer (-756 us/step) REFUTED** (72 % off). Reason: the 7 shared tasks still cost 117.79 us because the gu_m6 cost is dominated by the 22 shared rows, and running it on 7 instead of 21 tasks leaves CU fill worse; only the 14 singletons drop from gu_m6's ~16.3 us/expert to gu_row1's ~6.4 us/expert. Model corrected in `proof.json`/`p.json` (layer_overhead 900 -> 894.6975, forecast 8474.64 -> 8439.29 us/tok).
- **Slot split counted on our file** (COMMON UPDATE 33, S routes, 6-token windows): unique experts/layer mean 21.7, p10 16, p90 27-28; 1-row experts 65-66 %, 2-row 18-19 %, 3-row 7-8 %, 4-row 4 %, 5-row 2.5 %, 6-row 2-2.5 %. So a typical layer has ~14 singleton tasks and ~8 shared tasks (22 total, 36 rows), matching the probe layout (7 shared + 14 singletons).
