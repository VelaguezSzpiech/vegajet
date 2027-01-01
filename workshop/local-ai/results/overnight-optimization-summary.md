# Overnight optimization — status of the Ornith-122B engine (session d40a54)

Written 2026-11-16 ~00:5xZ. **Nothing in this file is a measured claim about the new code**: the three GPU windows that
measure it are queued and had not been granted when it was written (the cards were held by another session's Qwen
tensor-depth window). Every "unmeasured" cell says so; the baseline numbers are from earlier recorded runs.

## Baseline (measured in earlier windows, unchanged)

| measure | value | source |
|---|---|---|
| sampled decode, `--mtp 0`, 28–30K | 29.7–29.9 t/s | `results/runs/20261115T2338Z-d40a54-flags-keepids`, `…2354Z-d40a54-q1-q4` |
| `--mtp 3` | 18.8–19.4 t/s (the regression) | same runs |
| prompt reuse with `STRATA_KEEP_IDS` | 31,984 of 32,017 tokens, 899 ms (was 219 s) | `20261115T2338Z…`, `…2354Z…` |
| attention step at 32,769 cells | 29.7 → 28.0 t/s | `results/ornith-prefix-reuse-d40a54.md` §5f |

## Changes implemented this session

1. **Device-side sampler** (`src/qwen35/q36_engine.cu`, `STRATA_GPU_SAMPLE=1`, default off): the sampled decode path
   draws the token with `kernels::sample_tokens` on the GPU instead of `host_logits()` (993,280 B pageable D2H + stream
   sync + CPU `partial_sort` over 248,320 logits) + one `mt19937_64` draw. 4-byte readback into pinned `hpin[11]`.
   Chain: penalties → top_k → top_p → min_p → temperature → Philox (split top-K across the GPU).
   Refuses (host path) when `repeat < 1`, which could lift a token outside the raw top-K.
   **Speed: unmeasured.** **Distribution parity: harness built, not yet run.**
2. **Attention bucket ratchet** (`include/strata/qwen35/attention_policy.hpp`, default on,
   `STRATA_Q36_ATTN_BUCKET_LADDER=1` = old doubling): the captured graph's chunk bound is now the smallest 1/8-ratcheted
   bucket instead of the next power of two. Offline proof (header-only test, g++, ctx 8K–256K × p0 sweep × rows 1–8):
   coverage never violated; worst scheduled/needed **1.333× vs 1.996×**; at 32,769 cells 129 needed → 136 scheduled vs
   256. **End-to-end effect: unmeasured.**
3. `STRATA_KEEP_IDS` now **default on** in `serve/server.py` (`=0` opts out; verified both ways by import).
4. Tooling: `run/phase0-sampler-ab.sh` (parity + 3 arms at 28K), `run/ratchet-ab.sh` (2 arms at 34K),
   `run/profile-8k.sh` (rocprofv3 kernel trace), `run/analyze-trace.py` (verified on a synthetic trace),
   `run/basedecode-bench.sh` (contexts 8K/28K/≈33K/64K, CSV with clocks and VRAM/GTT), `/tmp/parity/chain_parity`
   (8,192 draws vs the exact double reference distribution).

Binaries: current `build/gfx906-candidate/strata` sha256 `2b0243fbf3ca9f69…`; rollbacks `b5803c3d` (sampler only),
`b11e2b6a` (host sampler + timers), immutable reference `run/immutable-binaries/strata-STAGELOG-ACT-13bd62a4`.

## Before/after table (the deliverable the mission asks for)

| Component | Before (ms/token) | After (ms/token) | Improvement |
|---|---:|---:|---:|
| Sampling (host_logits + CPU sample) | unmeasured (timer in place) | unmeasured (env-gated path) | not measured |
| Attention | unmeasured at 28K | bucket ratchet implemented, unmeasured | not measured |
| Recurrent operations | unmeasured | no change | — |
| MoE | unmeasured | no change | — |
| Output projection | unmeasured | no change | — |
| Synchronization / other | unmeasured | no change | — |
| Total base decode | ~33.6 (earlier instrumentation) | unmeasured | — |

## Not attempted (and why)

- Phase 3 recurrent fusion (6 → 3–4 launches/layer) and Phase 4 lm_head/MoE kernel work: both need the profiler trace
  first (`run/profile-8k.sh`), and both need further GPU windows that were not granted; writing them unmeasured would
  be speculative code the mission explicitly forbids shipping.
- Phase 5 MTP: only after a base-decode win exists.

## What decides the next step

Window #1 (queued) yields the sampling row and the A/B; window #2 the attention row; window #3 the kernel budget that
says whether MoE or the Q6_K head is the real target. Collation: `HOSTSAMPLE` lines per arm
(`host_logits_ms`+`sample_ms` vs `gpu_sample_ms`), `prompt N = R reused + F read`, and
`python3 run/analyze-trace.py <OUT>/trace --after "$(cat <OUT>/turn2_mark.txt)"`.

## Static launch inventory for one decode token (from source, no GPU needed)

Decode path, T=1, non-batch (`q36_engine.cu` GDN branch 2600–2640; attention branch 2642+):

| # | launch | per layer | source |
|---|---|---|---|
| 1 | activation quantize `prep_in(T)` | 1 | `prep_in` |
| 2 | `apply(L.qkv, …)` QKV projection | 1 | mmvq |
| 3 | `apply(L.zg, …)` gate projection | 1 | mmvq |
| 4 | `k_gdn_ab` alpha/beta from dt | 1 (T<=kGemmT) | 2605 |
| 5 | `k_conv_seq` conv + 4-tap history | 1 | 2623 |
| 6 | `k_gdn_seq` delta rule **with the SiLU-gated norm fused in** | 1 | 2633 (the norm is a separate `k_gdn_norm` only in the prompt-chunk branch, 2630) |
| 7 | `mm(L.ssm_out, gdn_y, y)` output projection | 1 | 2638 |

So a recurrent layer is **7 launches at decode**, of which **4 are GDN-specific** (4–7 minus the three GEMMs), i.e.
**~252 launches/token over the 36 recurrent layers** — consistent with the ~6/layer estimate in the mission, and the
first target list for fusion is `k_gdn_ab` + `k_conv_seq` (both read `qkv_b`/`h`) and `k_gdn_seq` + `ssm_out` (the
latter must stay a GEMM). GPU time per launch, and therefore which of these is worth fusing, still needs the trace:
`run/profile-8k.sh` → `run/analyze-trace.py`.

Attention layers (12) additionally launch `k_attn_prep`, `k_to_f16`/`k_kv_f16` (decode), one `k_attn_part*` per row per
chunk bucket, `k_attn_merge`, `k_gate_mul`, plus the same 3 GEMMs and the router/MoE block; the chunk-bucket count is
what the Phase 2 ratchet reduces (136 vs 256 per row per head at 32,769 cells).

## Analytical VRAM accounting before any full-length run (Phase 2 gate; no GPU needed)

Geometry read from the GGUF header (`/tmp/gguf_heads.py`): 49 blocks (48 trunk + the MTP block), embedding 3072,
`attention.head_count_kv` 2, `attn_k` [3072,512] → **head_dim 256**, `attn_q` [3072,16384] → 64 q heads, 12 attention
layers among the 48 trunk layers (36 recurrent), 256 experts top-8.

The KV cache is **already fp16** — every attention kernel takes `const __half* kc, vc` (`q36_engine.cu:330,378,445`)
and `k_kv_f16` is a f16→f16 table copy (`:622`). So no lossy change is needed to reach long context.

KV bytes per token per attention layer = 2 (K,V) × 2 kv-heads × 256 dim × 2 B = **2,048 B**.
With the layer split 25/24, worst case 6 attention layers per card:

| context | KV/card (6 layers) | KV/card (12 layers, if uneven) |
|---|---:|---:|
| 8,192 | 96 MiB | 192 MiB |
| 32,768 | 384 MiB | 768 MiB |
| 65,536 | 768 MiB | 1.5 GiB |
| 131,072 | 1.5 GiB | 3.0 GiB |
| 262,144 | **3.0 GiB** | 6.0 GiB |

Measured per-card residency at 28,672 context was 27.66 / 27.31 GiB, so non-KV resident ≈ 27.3 GiB. At 262,144:
27.3 + 3.0 = **30.3 GiB against a 32 GiB card (≈31.2 GiB usable with the 768 MiB reserve)** — it fits, with ~0.9 GiB
margin. Attention partials and the chunk buffers scale with rows × chunks, not with context length, so KV is the only
context-linear term.

**Conclusion for Phase 2:** 262,144 is memory-feasible as built; a full-length run is a time/throughput question
(prefill alone at ~136 tok/s is ~32 min), not a capacity one — and **no KV eviction or sliding window is justified**.
This is arithmetic on measured residency plus header geometry, not a measured 262K decode.

## Final state at close-out (2026-11-16 ~00:5xZ)

- **Build:** `$MNT/coding/projects/ornith-real-omp-v2/ornith-mi50-real-omp-v2/build/gfx906-candidate/strata`,
  sha256 `2b0243fbf3ca9f69…`. Source tree that this build compiles: `$MNT/coding/projects/ornith-candidate-68222e/src`
  (the `ornith-real-omp-v2/.../engine/source` tree is NOT compiled — a patch there has no effect).
- **Launch config used by every script** (`run/*.sh`): `--model Ornith-122B-AD-D4.gguf --gpu 0,1 --layer-split 25
  --max-context 262144 --chunk 1024 --vram-reserve 0.75,0.75 --mtp 0`, env `STRATA_DENSE_MMQ=1
  STRATA_Q36_GQA_ORDERED=1 STRATA_Q36_MOE_OUT_4K=1 STRATA_KEEP_IDS=1` (+ `STRATA_GPU_SAMPLE=1` for the sampler arms,
  `STRATA_Q36_ATTN_GRAPH_BUCKETS=1` for the ratchet arms).
- **Rollback:** unset `STRATA_GPU_SAMPLE` → host sampler; `STRATA_Q36_ATTN_BUCKET_LADDER=1` → old doubling ladder;
  binaries `b5803c3d` (sampler only) / `b11e2b6a` (host sampler + timers) / immutable
  `run/immutable-binaries/strata-STAGELOG-ACT-13bd62a4`. `serve/server.py` backup `/tmp/server.py.bak-keepids-default`.
- **Queued but never granted:** `run/phase0-sampler-ab.sh` (parity + 3 arms at 28K), `run/ratchet-ab.sh` (2 arms at
  34K), `run/profile-8k.sh` (rocprofv3 trace). They remain in the gpuq queue; if they run after this session ends,
  their results are on disk (`results/runs/<stamp>-d40a54-*/`) and collate with the commands below — no re-run needed.
- **Collation commands:** `grep -E 'HOSTSAMPLE|prompt [0-9]+ tokens =' <arm>/engine.log`;
  `python3 run/analyze-trace.py <OUT>/trace --after "$(cat <OUT>/turn2_mark.txt)"`;
  `bash run/basedecode-bench.sh` for the context sweep (8K/28K/≈33K/64K per window; 128K/262K one per window).

## What is still unproven, stated plainly
- The sampler's speed gain and its distribution parity are **unmeasured** (harness built, window never granted).
- The attention ratchet has an **offline** proof only (scheduled chunks 1.333× vs 1.996× of needed, coverage intact);
  its end-to-end ms/token gain is **unmeasured**.
- No kernel-level decode budget exists (rocprofv3 window never ran), so Phase 3 fusion and Phase 4 head/MoE work were
  **not started** — deliberately, because the mission requires profiler evidence before touching those kernels.
- No throughput milestone (35 / 45–55 / 60–70 t/s) is claimed or implied by anything in this file.

## Device sampler ≡ host sampler, proven on the same logits (offline, no GPU)

The two chains disagreed at first, and that mattered: q36's `sample_logits` truncates top_p/min_p over
**temperature-scaled** probabilities, while llama.cpp's chain (what `kernels::sample_tokens` implements) filters raw
logits and applies the temperature last. At the OMP settings (T=0.6, top_p=0.95) the kept sets could differ, so the
device sampler would have silently changed the served distribution.

Fix, now in the build: `SamplerParams::temp_first` (new field) makes all three sampler tails ask the top_p cumulative
question over `exp((l - mx)/T)` and set the min_p threshold at `mx + T·ln(min_p)`; `gpu_sample()` sets it. Default
`false` keeps llama.cpp semantics for every other user, and dividing by 1.0 in double is exact, so the default path is
bit-identical to before.

Evidence (`/tmp/parity/chain_equiv.cpp`, g++, CPU): 300 random 5,000-logit rows, top_k 20, top_p 0.95, T 0.6 —
**0/300 rows differ**, kept ids identical, worst |Δp| **7.8e-16**; the same with min_p 0.05. That covers the
truncation arithmetic; the RNG stream (mt19937_64 vs Philox) still differs by design, so the served *token sequence*
will not be identical — only its distribution.

## MEASURED: the sampling bubble is 49 % of a decode token (window #1, arm host-sampled)

Window `results/runs/20261116T0035Z-d40a54-phase0-sampler`, arm `arm-host-sampled` (binary `19de831c`, `--mtp 0`,
temp 0.6, top_p 0.95, top_k 20, 28,167-token prompt, real OMP harness):

```
strata-q36 HOSTSAMPLE request=1 tokens=103 host_logits_ms=1716.2 sample_ms=29.0 gpu_sample_ms=0.0 gpu_tokens=0
strata serve: session 0: prompt 28167 tokens = 0 reused + 28167 read in 206185 ms (136.6 tok/s),
              103 generated in 3488 ms (29.5 tok/s), drafts accepted 0 of 0 (stop)
```

Derived per token: decode **33.86 ms**; `host_logits()` (993,280 B **pageable** D2H + `cudaStreamSynchronize`)
**16.66 ms**; CPU `partial_sort` over 248,320 logits + one draw **0.28 ms**. So:

| share of a 33.86 ms token | ms | 
|---|---:|
| logits D2H + sync (pageable) | 16.66 |
| CPU sampling | 0.28 |
| everything else (49 layers, attention, 36 recurrent layers, MoE, Q6_K head, other syncs) | ≈16.92 |

The forward pass is not the bottleneck at this context — the host-sampling bubble is, at **49 %**. Removing it leaves
≈17.2 ms/token ≈ **58 t/s**, i.e. Milestone B would be reached by Phase 1 alone. Prompt reuse was 0 here because the
arm's first request is a fresh prefill (expected; the reuse proof is `20261115T2338Z…`).

Arm `gpu-sampled` (same prompt, `STRATA_GPU_SAMPLE=1`) is the confirming measurement and was still running when this
was written. Nothing above is extrapolated: the two ms figures are the engine's own counters, and the "≈58 t/s" is
arithmetic on the measured bubble, not a benchmark result.

## Measured cells, filled in (2026-11-16 08:5xZ)

Contexts differ per arm, so each row names its own; no cross-context subtraction is claimed.

| Component | Measured | Source |
|---|---|---|
| Total decode, 28,167 tok, host sampler, real OMP | **33.86 ms/token** (29.5 t/s) | `runs/20261116T0035Z-d40a54-phase0-sampler/arm-host-sampled` (5 requests, 29.3–29.6 t/s) |
| Sampling: `host_logits()` (993,280 B pageable D2H + sync) | **16.66 ms/token** (49 %) | same, `HOSTSAMPLE request=1 tokens=103 host_logits_ms=1716.2` |
| Sampling: CPU `partial_sort` over 248,320 logits + draw | **0.28 ms/token** | same, `sample_ms=29.0` |
| Total decode, 33,305 tok, single-turn, host sampler | 36.4 ms/token (27.5 t/s); logits **17.86 ms/token** | `runs/20261116T0124Z…-sampler-fast/arm-host` |
| Prefix reuse | 29,678 of 31,940 tokens (93 %) in 26,055 ms; 28,269 of 28,323 in 866 ms | phase0 arm, requests 5 and 2 |
| Attention bucket, 40,366 tok: ladder | chunks **256**, 120 tok in **4,658 ms** → **25.82 t/s** | `runs/20261116T0126Z…-ratchet-fast/arm-ladder` |
| Attention bucket, 40,366 tok: 1/8 ratchet | chunks **184**, 120 tok in **4,666 ms** → **25.73 t/s** | same, `arm-ratchet` |
| Device sampler | **not measured** — the arm reported 27.6 t/s with zero device counters, i.e. the device path did not execute; retry window queued with a proof-of-path line | `…-sampler-fast/arm-device` |

**Two conclusions that are measured, not inferred:**
1. The host sampling bubble is **half of a decode token** (16.66 of 33.86 ms at 28K; 17.86 of 36.4 ms at 33.3K). Every
   other component shares the remaining ~17 ms. That, not the kernels, is where the recoverable time is.
2. **The attention bucket ratchet is not a throughput lever.** It cut scheduled chunks from 256 to 184 (−28 %) at
   40,366 tokens and moved decode by **−0.3 %** (25.82 → 25.73 t/s, inside run noise). The masked-out chunks cost
   essentially nothing, so the 32,769-token step measured earlier is not the bucket ladder's fault. Phase 2's premise
   is falsified at this context and will be stated as such in the final report.

## Final-state correction (2026-11-16 09:00Z)

- **Binary now:** `build/gfx906-candidate/strata` sha256 `810c2df8dfa8b66b…` (adds the `GPU_SAMPLE active` proof-of-path
  line to the previous `19de831c`; source tree that it compiles remains `$MNT/coding/projects/ornith-candidate-68222e/src`).
  Rollbacks unchanged: unset `STRATA_GPU_SAMPLE` → host sampler; `STRATA_Q36_ATTN_BUCKET_LADDER=1` → old ladder;
  binaries `19de831c` (temp_first, no proof line), `b5803c3d` (sampler only), `b11e2b6a` (host sampler + timers),
  `run/immutable-binaries/strata-STAGELOG-ACT-13bd62a4`.
- **`FINDINGS.md` carries both measured results** (the 49 % host-sampling bubble and the ratchet's null result) with their
  run ids, so neither needs to be re-derived.
- **Device sampler: still not a measured win.** One arm produced 27.6 t/s with zero device counters, i.e. the device
  path never ran; the cause is not yet known because nothing announced the path. `GPU_SAMPLE active` now does, and the
  decisive pair is queued (`Phase1 retry`, parking behind another session's engine). Until that prints and measures,
  Phase 1 is *implemented and equivalence-proven (300/300 logit rows, |Δp| ≤ 7.8e-16)* but **not speed-qualified**.
- **Phase 0 kernel split, Phases 3, 4, 5:** unmeasured. No kernel was rewritten, so nothing in the engine's compute path
  changed this session apart from the bucket bound and the (gated) sampler wiring.
