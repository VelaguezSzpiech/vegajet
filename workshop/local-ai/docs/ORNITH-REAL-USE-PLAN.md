# Real-use optimization plan — every model, every session

**THE GOAL: OMP RUNNING AT 60-65 t/s AT FULL CONTEXT (262144). EVERY FUTURE SESSION TESTS INSIDE OMP AT FULL CONTEXT. NO EXCEPTIONS.**

**Standing user instruction, 2026-11-15.** We optimize for **real OMP agent usage at full context**, not for
benchmark harnesses. A benchmark number that does not transfer to a real OMP turn is not a win, it is a measurement
artifact. This plan is the working document for that goal; `AGENTS.md` holds the binding rule and
`GOLDEN.md` G-MS-15 the proven fact.

## 0. The rule (applies to every model we serve)

1. **Measure real OMP sessions.** Drive the installed `createAgentSession` (or a real client against the
   served endpoint) with real tools and real prompts.
2. **Configure full context.** Start the engine at the model's full context (`--max-context 262144` for
   Ornith). The request need not populate it; the configuration must be full.
3. **Report both numbers, labelled, never mixed** — the benchmark figure and the real OMP figure.
4. **Record** prompt tokens read, prefill t/s, decode t/s, speculation acceptance, context used.
5. **Parity gate.** A faster arm that changes the output is a bug, not a win.

## 1. Where Ornith stands (measured 2026-11-15)

| what | number | source |
|---|---:|---|
| benchC decode, best arm (C9 = MTP3 + `MOE_OUT_4K` + `EXP_MODE=8`) | **67.8 t/s** | run `20261115T1212Z-68222e-ornith-benchc2` |
| benchC decode, no MTP (C0) | 43.0 t/s | recorded baseline |
| **real OMP turn, 21.7K–27.7K context** | **19–25 t/s** | run `20261115T1305Z-68222e-ornith-omp-fullctx-r5` |
| real OMP prefill at 21.7K | 460 t/s | same run |
| speculation in real OMP | **0 drafts offered, every request** | same run |

Two defects explain the gap, and they are independent.

## 2. Workstream A — make speculation run under real OMP traffic

**Defect.** `spec = mtp_d > 0 && !needs_logits()`, and
`needs_logits() = temperature > 0 || repeat != 1 || freq != 0 || present != 0`. The OMP client sends a
temperature (model card 0.6), so every real request runs non-speculative: `drafts accepted 0 of 0`.

| step | what | expected | cost |
|---|---|---|---|
| A1 | Measure CLI at 22K, MTP0 vs MTP3 (arms B/C of `bench-depth-diag.sh`) | sizes the win before any code | 1 GPU window, ~4 min |
| A2 | **Greedy path**: client sends `temperature: 0`, or the serve config forces greedy for tool-call turns | recovers the whole MTP win immediately, no code | config only |
| A3 | **Sampled speculative verification**: replace the argmax comparison in `spec_step` with rejection sampling (accept with `min(1, p_target/p_draft)`, sample the residual on rejection) | keeps the client's temperature **and** the speedup — the correct production fix | code in `spec_step`, moderate |
| A4 | Verify: acceptance rate, decode t/s, and output-distribution parity on a fixed eval (not greedy-id parity, which no longer applies) | — | 1 GPU window |

**Why A2 first:** it is free and it tells us whether the spec win is even worth A3. If greedy raises real
OMP decode from 23 to 55+, A3 is justified; if it barely moves, the depth tax (workstream B) is the real
blocker and A3 waits.

## 3. Workstream B — remove the depth tax

**Defect.** benchC decodes at ~256 tokens of context (43 t/s); real OMP decodes at 21.7K–27.7K (23 t/s).
Inside a single run the rate falls with depth (25.0 → 22.6). For comparison, Flash-Next/DSV41 on the same
silicon showed only a **21 %** tax at 68K, so 47 % at 22K is an implementation artifact.

Sanity check that rules out "it's just KV bytes": this model has **12 attention layers** (36 of 49 are GDN
recurrent with fixed state), so at 22K the KV traffic is ~45 MB/layer/token ≈ **540 MB/token ≈ 0.8 ms** at
700 GB/s. The observed tax is **+20 ms** — a ~20× anomaly, so something re-reads or re-materialises.

| step | what | expected | cost |
|---|---|---|---|
| B1 | `profile-depth.sh`: rocprofv3 per-kernel totals at 2K vs 22K, sorted by delta | names the kernel that absorbs the 20 ms | 1 GPU window, ~10 min |
| B2 | If it is the **split-K attention partials** (`pacc`/`pm`/`pl`): single-pass flash-style decode attention, no partial materialisation | the depth tax should collapse toward Flash-Next's ~20 % at 68K, i.e. near-flat at 22K | kernel work, largest item |
| B3 | If it is the **KV read pattern**: confirm the grouped GQA path is taken (`HD==256 && H/HKV<=16` holds: 32/2 = 16) and that each KV head is read once per 16 query heads | up to 16× less KV traffic if it is not | small |
| B4 | **int8 KV at depth** as an independent lever: halves KV bytes; re-measure at 20K+ (the "f16 is faster" result was measured shallow) | up to ~2× on the attention read at depth | config, 1 window |
| B5 | Verify: 2K vs 22K decode within ~10 % of each other | — | 1 GPU window |

## 4. Workstream C — keep what already works

- Adopt **`MOE_OUT_4K` + `EXP_MODE=8`** (67.8 vs 65.4 in benchC; parity clean).
- **`--layer-split 25`**, never 26 with `SPLIT_MMQ` (page fault, see `results/benchmarks.md`).
- f16 KV, 150 W, all guards, `HSA_ENABLE_SDMA=0`, `ROCBLAS_TENSILE_LIBPATH=$HOME/gfx906-tensile-63`.
- Do **not** re-add `HIP_SWIGLU_FUSED` or `LOOKUP` on top of C8: measured +0.0 %.

## 5. Acceptance criteria for "real-use optimized"

A change is adopted only when **all** hold, measured on a real OMP session with the engine configured at
**262144 context**:

1. decode **60-65 t/s** (hard floor 55) at full configured context, against today's 19-25;
2. prefill ≥ **400 t/s** at 20K (today 460 — must not regress);
3. speculation acceptance recorded and non-zero (today zero);
4. output quality unchanged on a fixed eval (sampled requests: distribution parity, not greedy ids);
5. no GPU page faults, no guard trips, no VRAM exhaustion at 262144 configured context.

## 6. Order of work

1. A1 + B1 in one GPU window (measure before changing anything) — **next**.
2. A2 (greedy config) — free, immediately measurable.
3. B2/B3 (attention at depth) — the largest single fix.
4. A3 (sampled speculation) — only if A1/A2 show the spec win is real.
5. B4 (int8 KV) — independent, cheap to test.
6. Re-run the acceptance criteria; only then call it optimized.

## 7. What not to do

- Do not quote a benchC/benchP number as real-use speed.
- Do not adopt an arm on benchmark gain alone; it must survive a real OMP turn.
- Do not tune the synthetic prompt (its 98 % acceptance is an artifact of a degenerate output).
- Do not raise the power cap (measured flat above 150 W) or swap to a smaller quant (Q8_0 dense is slower).
