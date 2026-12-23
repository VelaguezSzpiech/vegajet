---
name: inference-optimisation
description: "Hill-climb local LLM serving speed on any hardware and quantization: compute ceilings first, run noise-controlled single-change experiments, keep a ledger, verify token parity, and report qualified results for decode, prefill, TTFT, and speculative decoding."
---

> VegaJet workstation note: use `gpuq`, `bench_op_ling` (`vj_microbench`), `--warm-arms`, and `vj_xray` instead of generic HTTP-server scripts; `scripts/` is intentionally omitted here.

# Inference Optimisation Loop

1. Measure the baseline.
2. Calculate the theoretical ceiling.
3. Change one thing.
4. Measure against controls.
5. Keep or reject, and write down why.
6. Repeat until the remaining gap needs out-of-scope work; then qualify and publish.

See [ceilings and a worked example](benchmarks/ceilings.md), [measurement pitfalls and statistics](benchmarks/methodology.md), [levers by payoff](benchmarks/levers.md), [hardware and engine traps](benchmarks/gotchas.md), [qualification and reporting](benchmarks/publishing.md), and [example configurations](../examples/).

## Before Touching Anything
- Record targets and constraints: c1 decode, cN decode, prefill at several lengths, TTFT, startup, memory cap, required context length, and which quality trades are allowed (lossless vs labelled lossy).
- Inventory accelerator, memory type/size/unified status, driver, engine version, model, quantization, and current launch command.
- Measure real device-copy bandwidth, large-GEMM throughput, and clocks under load; do not trust spec sheets.
- Read existing experiment logs for this machine/model. Do not rerun a rejected experiment without a new reason.
- Create a working directory with `PLAN.md` (timestamped experiments and verdicts), `THEORY.md` (ceilings), `ledger.jsonl`, `configs/`, and `best-config.json`.

## Ceilings First & Delete -> 5x-15x Clean-Slate Mode
- Compute ceilings before editing: decode `floor = bytes/measured_BW + collective_floor`; prefill ~= FLOPs / (50% peak); speculative divides target bytes by accepted length plus draft cost.
- **Rank by physics wasted:** Sort buckets by `actual_ms - floor_ms` and multiple above floor. Treat `>=3x` above floor (`<35%` BW) as broken; do not micro-tune buckets already `>=65%` BW unless deleting launches or barriers around them.
- **Delete -> Clean-Slate -> Stepping Stones:** First try to delete the bucket to `0.00 ms` (algebraic fold, load-time absorption, dispatch collapse); else race 2–3 radically different clean-slate rewrites (reject timid 5–10% patches on starved buckets). Preserve parity-clean stepping stones that slash launches/VGPRs/LDS even if commit #1 is speed-neutral.
- Report progress as % of practical ceiling; if a target exceeds the arithmetic ceiling, say so early.

## Ground Rules & Anti-Cheat
- Serialize exclusive GPU runs; respect the queue/safety manager and never bypass resource limits.
- Only warmed runs count; keep weights resident across interleaved uncached `base -> cand -> base` controls with stable clocks.
- **Ironclad Anti-Cheat:** Never loosen ISA/ABI gates, bit-exact reference token parity (3/3 or 4/4; label explicit `<=5%` turbo arms separately), or real silicon timing. A faster wrong path is a bug.
- Report medians, variance, cold/warm status, and CLI tok/s separately from `(N-1)`-step `steps/s`.
- Drain cleanly before stopping servers; pin weights, engine commit, and kernel hashes before publishing.

## Qualify and Report
- Qualify the winner on full-context stability, memory cap, quality/token parity, repeatable A/B, and end-to-end metrics.
- Report a table with metric, baseline, current, ceiling, and measurement method (median of N, cold/warm, harness). State gains, why improvement stops, limitations, and any changed system state (power profile, servers, uncommitted code, branches).
- Document rejected levers and the reason in the ledger so future sessions do not repeat them.
