---
name: ornith-decode-regression-attribution
description: "Attribute an Ornith/Strata decode-speed regression on the 2x MI50 box to flag bundle vs MTP depth vs host-sampling bubble vs verify-row cost, with matched-prompt A/B and two engine timers"
---

# Attributing an Ornith/Strata decode regression (2x MI50, q36 engine)

Use when decode t/s drops after a change, or when someone claims a flag/split/speculation setting is the fix. Measure, do not argue: every claim below was wrong at least once before being measured.

## 0. Cheap falsifiers, before any GPU window

- **Check residency first.** The engine prints it at startup:
  `residency: card0 layers=[0,25) expert_bytes=... slots=256/256 every_layer device_used=... free=... CPU_experts=0`
  `CPU_experts=0` + `slots=256/256` means every routed expert is in VRAM: any PCIe-expert-streaming theory is dead on arrival. `--vram-reserve` is not a VRAM cap — the placement line's `reserve=` is 768 MiB.
- **Check the binary actually has the feature.** `strata --help` + `rg 'tensor_split|allreduce' src/qwen35 include/strata/qwen35`. The q36 engine has no tensor-split mode; only `--layer-split`, `--batch N`, `--batch-groups G`.
- **Check flag presence semantics.** `STRATA_Q36_MOE_OUT_4K` and one `STRATA_EXP_MODE` site are `getenv(...) != nullptr`: `=0` still ENABLES. Baseline arms must `env -u` them.
- **Check GTT, not just VRAM.** `cat /sys/class/drm/card*/device/mem_info_gtt_used` during the run; a flat 16-17 MB is normal overhead, a rising number is a spill.

## 1. Matched-prompt A/B (one window, N loads)

Both arms must receive **identical prompts** so the engine logs line up turn for turn. The OMP harness (`harnesses/omp-qual.ts`, 88K chars ≈ 28K tokens) does that automatically; use it rather than a synthetic prompt.

- Arm 1: `--mtp 0` + flag bundle; Arm 2: `--mtp 0` no flags. Same binary, config shape, caps (100 W).
- Read the engine's own lines: `prompt N tokens = R reused + F read in … ms, G generated in … ms, drafts accepted X of Y`.
- Compare **per matched turn**, not pooled: pooling across different contexts invents wins.

Result on 2026-11-15 (28-32K): flags +0.7..+1.6 t/s, `--mtp 3` −11 t/s at 41 % acceptance. Depth-3 speculation was the whole regression.

## 2. If speculation is implicated, split the cost

Add two per-request timers in `src/qwen35/q36_engine.cu` and print them on the `MTP_SAMPLED summary` line:

- `d2h_ms` = `sampled->prepare(T, n_vocab)` + `cudaMemcpyAsync(D2H)` + `cudaStreamSynchronize`. The host buffer is a plain `std::vector<float>` (pageable), so this is a blocking staging copy: rows × vocab × 4 B = 3.97 MB per window at vocab 248,320 and T=4, i.e. 1.89 GB per 476-window reply.
- `select_ms` = `sampled->select()`, which does `row.assign` (993 KB per reached row) + `sample_logits` (full-vocabulary softmax/top-k) on the host.

Then run three arms on the same prompt: mtp3-sampled (temp 0.6), mtp3-greedy (temp 0), mtp0-greedy. Report per arm: `accepted/offered`, `decode_ms/windows`, `d2h_ms`, `select_ms`. Greedy changes acceptance too, so attribute from the timers, not from t/s.

Arithmetic that makes the frame honest: mtp0 = 33.6 ms/step; a 4-row verify window should cost ~1.35× a 1-row pass (~45 ms) and would already give ~46 t/s at 2.07 tok/window. Measured 110 ms/window (3.29×) is the thing to explain.

## 3. What the source already excludes (do not re-investigate)

- MoE dispatch is grouped with duplicate-expert coalescing (`native_expert_grouped(L.L, grp_ptr, grp_start, n_groups, …)`), not a per-row loop.
- Recurrent snapshot/rollback (`spec_snapshot`/`spec_restore`) copies `ssm_v_heads·state²` + conv history for card0's non-attention layers only, device-to-device: tens of MB per window, well under a millisecond. Not the missing tens of ms.
- `sampled_rows` = Σ(accepted+1) exactly; 1,904 target rows per 988 tokens is the structural price of depth 3.

## 4. Profiling without profiling prefill

`rocprofv3` has no attach mode here, and a 30K prefill under profiling takes minutes. Instead: send the 28K prompt with `max_tokens 1` first (unprofiled), then profile the **next** turn — with `STRATA_KEEP_IDS=1` it reuses all 28K in ~0.9 s and goes straight to decode, so the trace contains only decode kernels. Isolate the decode interval by dispatch timestamps, then bucket per generated token: MoE GEMMs / 12-layer attention at depth / 36-layer SSM-conv / MTP draft + state restore / handoff + launch gaps.

## 5. Reporting rules

- Separate measured from inferred; quote the engine line, not a summary of it.
- Never present a pooled number across different contexts as a speedup.
- A config that is faster but degrades the answer is not a win; check the real client path.
- Record negative results with their numbers so the next session does not re-run them (tensor split, expert spill, client pruning, thinking strip).
