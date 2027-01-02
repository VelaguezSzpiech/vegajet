---
name: vegajet-math-engine
description: Agent-native formal math gate (`vj-math`) to prove optimization proposals and verify compiled kernels before editing VegaJet code.
---

# `vj-math` — Agent-Native Proof Gate

Run `vj-math` **before** writing or modifying any VegaJet kernel/runtime code.
All subcommands emit deterministic JSON to stdout (`--pretty` optional) with zero ANSI codes.

## Exit Codes
- `0` — OK / `PROVED`
- `1` — usage / input error
- `2` — `DISPROVED` (Amdahl / bound / dispatch regression / spec-to-code mismatch)
- `3` — `TAMPERED_SPEC` (immutable HW or Model SHA-256 lock mismatch)

## Mandatory Workflow
1. **Discover locked specs:**
   ```bash
   vj-math list
   ```
2. **Inspect baseline & top bottlenecks:**
   ```bash
   vj-math inspect --hw 3x_mi50_gfx906 --model ds41_giga_fitq_tp3 --workload all
   ```
3. **Check exact Amdahl / acceptance targets:**
   ```bash
   vj-math what-if --hw 3x_mi50_gfx906 --model ds41_giga_fitq_tp3 --workload repeat128 --delta-ms -6.5 --accepted 4.8 --target-tok-s 100
   ```
4. **Emit & prove a `proposal.json` (get schema via `vj-math schema`, pipe via `--proposal -`):**
   ```bash
   vj-math prove --hw 3x_mi50_gfx906 --model ds41_giga_fitq_tp3 --proposal proposal.json
   ```
   Proceed to code **only** if exit code is `0` (`PROVED`).
5. **1:1 spec-to-code gate after compiling:**
   ```bash
   vj-math verify-code --proposal proposal.json --actual-vgpr N --actual-spills S --actual-dispatches D --actual-grid G --actual-text-bytes B
   ```
6. **Replay the real weights (sealed samples, CPU only, needs numpy):**
   ```bash
   iron-rule sim --model ds41_giga_fitq_tp3 --check all --pretty   # codec | gemv | union | formats, --rows M
   ```
   `union` gives the distinct experts per layer, and so the bytes per step, for M rows of one text and for M
   independent streams. Every number names its provenance; `synthetic_states` is not a measurement. `formats` is
   weight error only, never a quality claim. New model: `tools/build_qwen4_spec.py`, `tools/sample_weights.py`,
   `tools/seal_samples.py`.

## Models with experts in host RAM (`ds41_iq1m_tp3`)
Use these; `offload` refuses this model because one average bandwidth is wrong for it.
```bash
iron-rule ram --model ds41_iq1m_tp3 [--config knobs.json]        # step bound, memory of every card and RAM, what is not modelled
iron-rule ram-prove --model ds41_iq1m_tp3 --proposal p.json      # {id, before:{knobs}, after:{knobs}, evidence:{knob:{label,source}}, refuted_if}
iron-rule ram-replay --model ds41_iq1m_tp3 --trace t.json --context-tokens N   # recorded routes, exact copied bytes with reuse
```
Knobs are listed in `engine/ram_tier.py` (KNOBS). `ram` gives an upper bound of tok/s, never a promise. An ESTIMATE gives HYPOTHESIS, not
PROVED. Share of experts on the cards and miss rate are separate inputs; take the miss rate from `ram-replay`.

## Rules
- Never bypass exit code `2` or `3`.
- Never edit locked HW/Model spec files to make a proposal pass.
- Reject proposals that claim single-kernel speedups above the Amdahl ceiling or add uncompensated dispatches.
- Lossy ideas (dynamic-k routing, 2-bit re-quantisation) use the separate bounded-quality scoreboard:
  set `quality_tier` (`q1_kl_001`, `q2_kl_002`, `q4_kl_0035`) plus one `bounded_quality` block with
  measured evidence (teacher-forced KL / top-1 >= 4096 tokens vs the lossless arm, live E[k_eff],
  silicon eta). Its proofs carry `scoreboard: bounded` and never count toward a lossless claim;
  proxy, synthetic or modeled evidence is DISPROVED. See `engine/bounded.py`.
- Lossless sharding of TP-replicated dense projections pays only when one site's replicated bytes
  per layer exceed `collective_us * BW * tp/(tp-1)` (16.1 MB at the live 12.8 us LL all-gather);
  check with `engine.bounded.dense_shard_audit` before building it.

## Calculated savings and lessons (2026-12-25)
`engine/kernel_model.py` (time of a kernel from bytes, weights, format, rows, launches; no model names inside), `engine/lessons.py` (kinds of change,
what they really gave, evidence a proof needs), `catalogs/KERNEL_OBS.json`, `KERNEL_FIT.json`, `LESSONS.json` (append only), `gate/order_check.py`
(races between queues), `gate/run_check.py` (was the change active). `tools/backtest_lessons.py` compares old and new credit with the measurements.
