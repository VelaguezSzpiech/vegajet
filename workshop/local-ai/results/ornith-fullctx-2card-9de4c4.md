# Ornith-1.5-122B on 2× MI50 at full context — measured (2026-11-14, session 9de4c4)

Status: **measured on this machine.** User request: run the tests only at the model's full context (262144),
4K prompts allowed. All rows are 2 cards, layer split, q8_0 KV, `--ctx-size 262144`, 4K prompt, 6 coding
prompts, `serve_bench.py`, 150 W cap, guard active.

## 0. Result

| Config | Decode t/s (median) | Prefill t/s |
|---|---:|---:|
| **D4, v1 expert kernel, MTP depth 2** | **46.75** | — |
| D4, v1 expert kernel, no MTP | 46.71 | — |
| D4, stock expert kernel, no MTP | 44.23 | — |
| D4, stock kernel, `build-hip` (separate build) | 44.22 | — |
| IQ3_XXS-B, stock kernel, no MTP (the file on `$MNT/d`) | 34.11 | 294.7 |
| *single card, 22 layers of experts on the CPU (baseline)* | *16.5–17.4* | *227–243* |

Two cards plus the right quant take Ornith from **17 → 46.75 t/s** at full context. The user's target was
40–60 with 60 as the aim; 46.75 is inside the band, 13 short of the aim.

### 0.1 What it feels like in an agent turn (the number to quote for OMP)

`serve_bench` prompts are 4K. A realistic OMP-shaped payload is ~16K: system prompt, tool schemas, code
context. Measured at full 262144 context, 16391-token prompt, 5 tool schemas, 512 max tokens, temp 0
(run `20261114T2057Z-9de4c4-ornith-omp-turn`):

| | cold turn | cached follow-up |
|---|---:|---:|
| time to first token | 34.17 s (prefill 479.6 t/s) | 0.22 s |
| decode | **37.22 t/s** | 37.15 t/s |
| wall for 439 tokens | 46.0 s | 12.05 s |
| tool call emitted | 1 | 1 |

Decode at a 16K prompt is ~20 % below the 4K-prompt figure (46.75) because attention over the context costs
more per token. **37.2 t/s is the realistic OMP decode rate**; prompt caching is what makes the second and
later turns of a conversation usable (0.22 s instead of 34 s).

## 1. What produced the gain, and what did not

| Lever | Effect | Evidence |
|---|---|---|
| Second card, all experts resident (no CPU experts) | **+100 %** (17 → 34 on the same file) | run `20261114T2027Z-9de4c4-ornith-2card-4k-r2` |
| Quant: IQ3_XXS-B → D4 (7.05 → 4.68 GB/token) | **+29 %** (34.1 → 44.2) | runs above, `…-fullctx` |
| `GGML_CUDA_IQ_MOE_FAST=1` (v1 expert kernel) | **+5.6 %** (44.23 → 46.71) | run `20261114T2049Z-9de4c4-ornith-fullctx-kernel-ab` |
| MTP depth 2 (`--spec-draft-n-max 2`) | **+0.1 %** (46.71 → 46.75) | same run, `…-fullctx` |
| `build-npc` (no peer copy) | +2.6 % at depth 0, +2.2 % at 4K (llama-bench, stock kernel) | run `20261114T2037Z-9de4c4-ornith-build-sweep` |
| `HSA_ENABLE_INTERRUPT=0`, `ROC_CPU_WAIT_FOR_SIGNAL=0`, `AMD_DIRECT_DISPATCH=1` | none (48.6–48.8 vs 48.5, noise) | same run |
| ROCm 10.1 / ROCm 7.2 builds | cannot run on this host (rc=127, missing runtime) | same run |
| Context 32768 → 262144 | **−6 %** (47.19 → 44.23) | runs `…-mtp-iqv1` vs `…-fullctx-kernel-ab` |

## 2. Corrections to earlier records (read before quoting anything)

1. **"v1 is 20 % slower than stock"** — true only at batch 1. At batch 2 (an MTP verify window) v1 is
   **212.9 vs 158.5 GB/s, +34 %**. Kernel test `20261114T2028Z-9de4c4-ornith-iq-moe-ab`.
2. **v3 fails correctness**: `v3/CPU max relative error … failed: error <= tolerance at 69` at batch 4.
   v2, v4 and v5 are slower than stock at every batch (v2 39–49, v4 58–130, v5 56–63 GB/s). Do not use them.
3. **"[quote removed]" is withdrawn.** It compared the owner's `build-hip` number from another
   day/harness (41.9) with this session's `build-iq` number (49.87). Same build, same harness, same day:
   **+5.6 %**. `build-iq` with the kernel off equals `build-hip` (44.23 vs 44.22).
4. **MTP does not pay once the kernel is fast.** On the stock kernel depth 2 was worth +12.6 % (41.9 → 47.19
   in this session's harness); on v1 it is +0.1 %. The verify window stops being the bottleneck.

## 3. Where the remaining 13 t/s would come from

At 46.75 t/s a token costs 21.4 ms. The profile (`ornith-fast/README.md`, D4, stock kernel) is 21.9 ms GPU
plus ~2 ms host: experts 9.2, dense Q4_K 4.7, head 0.87, norms 0.85, DeltaNet 0.78, other ~5.5. The v1
kernel takes the expert term to roughly 7.5 ms.

- **llama.cpp is nearly exhausted.** No-peer-copy is +2.6 %, the kernel +5.6 %; the feasibility study puts the
  serial-window ceiling at 50–62 t/s and says pipelining across the cards is architecturally hard in
  llama.cpp (1,500+ LOC, upstream-incompatible).
- **The 57–85 t/s band (central ~70) needs the q36 engine**: two-card placement, graphs under layer split,
  pipelined successor windows, and a subset draft head — about 2–3.5k LOC and several weeks
  (`ORNITH-75-FEASIBILITY.md` §2, §4).
- **Cheap next step, ~1 h:** rebuild `build-iq` with `GGML_CUDA_NO_PEER_COPY=ON` to stack the two measured
  wins (~+2.5 % → ~48 t/s).

## 4. Hardware finding

The two cards do not have the same host link:

```
<pci-45> -> root port <pci-43>:  8 GT/s x8   (Gen3 x8)
<pci-48> -> root port <pci-46>:  8 GT/s x16  (Gen3 x16)
```

The endpoints report 16 GT/s x16 from their internal bridge (the known trap on this board). In layer split
the x8 costs ~0.8 ms per 2048-token prefill batch (12.58 MB crossing at 8 vs 16 GB/s), so it does **not**
explain any decode or prefill number here. It would matter for tensor split, CPU-expert paths and weight
loading. Moving card 45 to a free x16 slot is a physical change and a user decision.

## 5. Reproduce

```bash
# full-context best config (46.75 t/s), 2 cards, 4K prompt
D=~/Desktop/strata-tp-work/src/ornith-fast; F=~/src/llamacpp-gfx906-furnace
env CTX=262144 SM=layer BIN=$F/build-iq/bin EXTRA_ENV="GGML_CUDA_IQ_MOE_FAST=1" \
  flock -w 600 ~/local-ai/run/gpu.lock \
  $D/serve_run.sh ornith-full $D4 -n 6 --temp 0 --ctx-tokens 4000 -- --spec-draft-n-max 2
```

Scripts: `run/ornith-2card-9de4c4.sh`, `run/ornith-iq-kernel-ab-9de4c4.sh`,
`run/ornith-mtp-iqv1-9de4c4.sh`, `run/ornith-build-sweep-9de4c4.sh`, `run/ornith-fullctx-9de4c4.sh`,
`run/ornith-fullctx-ab.sh`.

## 6. Evidence index

- `results/runs/20261114T2027Z-9de4c4-ornith-2card-4k-r2` — IQ3_XXS-B, 34.11 t/s, 294.7 prefill.
- `results/runs/20261114T2028Z-9de4c4-ornith-iq-moe-ab` — kernel table, batch 1–4, correctness.
- `results/runs/20261114T2029Z-9de4c4-ornith-mtp-iqv1` — MTP depth sweep at 32K context.
- `results/runs/20261114T2037Z-9de4c4-ornith-build-sweep` — npc / ROCm / HIP env.
- `results/runs/20261114T2044Z-9de4c4-ornith-fullctx` — full context, stock vs v1+MTP2.
- `results/runs/20261114T2049Z-9de4c4-ornith-fullctx-kernel-ab` — same-build A/B at full context.
- `~/Desktop/strata-tp-work/src/ornith-fast/{README.md,ORNITH-75-FEASIBILITY.md}` — owner's prior work.
