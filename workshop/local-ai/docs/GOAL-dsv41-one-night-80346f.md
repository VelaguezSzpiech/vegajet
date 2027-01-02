# GOAL — DeepSeek-V4.1-Flash-1017 on this PC, one night (2026-11-12 → 2026-11-13)

Status: ACTIVE. Owner: session 80346f. User decision: `docs/DECISIONS.md` 2026-11-12 22:30Z (DeepSeek only).

## Paste this as the prompt (or run it with `/loop` so the session self-paces through the night)

```
Read docs/GOAL-dsv41-one-night-80346f.md and execute it. Do not stop until the DONE criteria are met
or a HARD BLOCKER from that file is hit; at each wake-up, re-check state, advance the next phase,
and report one line of progress. No questions to me unless a hard blocker needs my decision.
```

## Objective

Run **ISTA DeepSeek-V4.1-Flash-1017 GSQ-RCO Coder IQ2_XXS** (`$MNT/coding/models/dsv41-flash-1017-coder/`) on
**2× MI50 + RTX 3070 + RAM + NVMe** through our own gfx906 port of Strata's `strata-dsv41` engine, as fast as
possible. Long-term target: 40–50 t/s decode in populated long-context agentic coding.

## DONE for tonight (all required)

1. `strata-dsv41` (or our fork of it) **builds for gfx906** in `mixa3607/rocm-gfx906:6.4.4-complete`; commit + sha256 recorded.
2. **Correct output on the MI50s:** a coding prompt yields coherent, correct code; token-level check against a
   reference (CPU path or a second engine) on ≥ 64 tokens with no divergence beyond documented quant noise.
3. **A recorded speed run on both MI50s** via `scripts/bench_record.py` (populated unique context, cold + follow-up
   turn, ≥ 3 repeats, no guard trip), with the result in `results/benchmarks.md` and `START-HERE.md` §6.
4. **Speed iteration until morning:** after the first number, keep applying the highest-value lever (placement,
   RAM-tier experts, 3070 tier, tensor split, kernels, DSpark/MTP), one change per recorded A/B, until 40–50 t/s
   is reached or no justified lever remains. Write the handoff (`~/.omp/handoffs/2026-11-13-80346f-dsv41.md`).

## Phases (timeboxed; run independent work in parallel)

| # | Work | Who | Box | Exit |
|---|---|---|---|---|
| 0 | Port audit, engine playbook, placement model | 3 agents (running) | → 23:45 | `results/dsv41-gfx906-port-audit-80346f.md`, `results/dsv41-engine-landscape-80346f.md`, `results/dsv41-placement-model-80346f.md` |
| 1 | gfx906 compile port in a **new tree** `~/src/strata-dsv41-gfx906` (never the `strata-fn*` trees: another session owns them). Reuse the Ornith port patterns (`results/ornith-strata-build-notes.md`) | Codex `--model gpt-6-luna --effort medium` on independent files + Claude integrating | → 02:00 | clean build, `--help` runs |
| 2 | Correctness on one MI50 with shards (Engram may still be downloading: start as soon as it has `.ok`) | Claude | → 03:30 | DONE 2 |
| 3 | 2× MI50 split + host-RAM expert tier; first recorded run | Claude + Codex | → 04:30 | DONE 3 |
| 4 | Speed loop: 3070 as tier/drafter, tensor split, kernels, DSpark | Claude + Codex | → morning | DONE 4 |

Delegation rules: Codex Sol only at `medium`/`low` (user rule). Each agent gets a narrow, file-scoped brief;
verify every agent claim against the code or a recorded run before relying on it.

## Constraints that stay in force (AGENTS.md)

- **GPU ownership (W3):** both MI50s are held by the "Desktop" session. Ask it by peer message, or get the
  user's word, before any GPU load. Builds and `--help` are not GPU work.
- **Safety:** `mi50-guard` stays up; caps per `docs/DECISIONS.md` (150 W); never bypass the guard or retry a trip at a
  higher cap; no pp_table/firmware writes.
- **Evidence:** every number via `bench_record.py`; label everything else external or inference. Untested is not done.
- **Files:** download only through `scripts/fetch_hf_verified.sh`; a file counts only with `.ok`. Deletions need
  the user's approval.
- **Model trimming:** allowed (user decision). Record which experts were dropped and their measured effect on quality.

## HARD BLOCKERS (stop and ask the user)

- GPU ownership not granted within 30 min of being needed.
- A guard trip or a kernel/driver crash (record it; do not retry blind).
- Download verification fails twice for the same file.
- A step would need a purchase, firmware, power above policy, or deleting files not covered by an approval.

## Live state at writing (2026-11-12 22:45Z)

- Download: 5 parallel verified fetches, line ≈ 12–15 MB/s, ETA ≈ 02:30–03:00Z. Logs `run/dsv41-download-80346f/`.
  Shard 1 `.ok`; shard-6 symlink → Engram in place; shard-2 resume point byte-checked against HF (match).
- Engine sources with `src/dsv41`: `~/src/strata-mi50` (xxDoman gfx906 fork, `2c3cbc98`), `~/src/strata-0.2.12`.

## Deviation log
- 2026-11-13 02:20Z (80346f): DONE 1 names `mixa3607/rocm-gfx906:6.4.4-complete`; the DeepSeek engine is instead built in
  `strata-gfx906-builder:latest` (ROCm 7.2.1) and run in `xxdoman/llama-mi50-rocm7.2:v5` (ROCm 7.2.0, has gfx906 rocBLAS),
  following the fork's own `deploy/mi50` route. Unit tests and the c1 runs pass on that pairing; the version skew (7.2.1
  build / 7.2.0 runtime) is recorded in every run manifest.
