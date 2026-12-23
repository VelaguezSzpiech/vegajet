---
name: vegajet-mtp-and-spec
description: Embedded nextn and DSpark verification on MI50 — slot parity, replay prewarming, context bounds and lockstep AQL submission.
---

# MTP and speculative decode

## Verify the model first
- `straight_ready` and `local_fr_head` are GQA-specific. Exclude MLA+MoE. Reduce logits across all three ranks; rank 0 has only one third of the head.
- `nextn` hnorm reads `r0.h_nextn_va` after `output_norm`. Pair `(h_t, embed_{t+1})` at `pos+1`. Check `eh_proj` Q8/W4, `eh_sub4` and `VEGAJET_MTP_EXPERT_Q8`.
- Match target and draft RoPE layout and inverse RoPE on `o`. Compare every batched slot against the scalar verify oracle, not just slot 0. A `readfirstlane` bug doubled slot 1.
- Check hidden dtype, absorbed gamma, prompt KV, combine rows, router dtype and clamped K. Require `bd.barrier=true` and `__syncthreads()` after `sm_ell[m]`.
- For dense W4 verify set `w4_mode=1` and `mla_kv_slot0` in `MtpFastDesc`. Mirror new scalar phases in `expand_verify`; check every rank for serial fallback.
- Test real asymmetric DSpark stages. Measure emitted tokens/step divided by ms/step, not acceptance alone. Check `VEGAJET_SPEC_CASCADE`; ZeroTaxCascade disables speculation at B≥3.

## Separate template misses from packet replay
- `reuse=1` does not mean a verify template hit. Inspect `template_hits`, `template_builds` and `expansion_ms` per width and position. First use caused 5–9 ms spikes.
- Prewarm the real emitter on private rank state after binding. Cover short, 128-slot crossing, wrapped and post-indexer windows. At M=12 there are up to 47 candidate windows. Keep exact masks when seed writers outnumber attention grids.
- Cache only validated full tables, never live epochs, submissions or partial builds. Patch fresh epochs and preflight on first use. Unsupported shapes stay lazy; `VJ_DS41_VERIFY_PREWARM=0` is the control.
- Live TP3 short probes: 49/49 MRI steps hit without a build. This does not cover every crossing, tree or tail. Invalidate templates and prebaked rings on code changes.

## Limits and regression gates
- Keep lean M≤4 LDS ≤12 KiB, separate wider variants. A shared 16.1 KiB variant reduced occupancy and slowed even M=3. Compare grouped verify against actual unique experts, not M copies of trunk traffic.
- Before patching positions, check `rows <= capacity - pos` for valid `pos`, including direct prompt seeds. At 1,048,576 capacity the last valid M=12 start is 1,048,564. Test the next start as a negative control.
- Count actual packets including barriers, not just launches. Keep each TP chunk <2,048 in rank lockstep and wait between chunks. A grouped prompt can exceed one ring even when verify fits.
- Test prompts 300, 1,537 and ≥16,400 tokens, prefix hits at 129 and 1,537, and rollback. Avoid `VEGAJET_VERIFY_N3=1` and multi-WG `gdn_split` (token-0 mismatch).
- On mismatch use `VJ_DUMP_MTP=1`, one-step layer trace, CPU oracle and `DIAGNOSIS.md`. Require repeated exact token matches, not just deterministic output. Use the [fast debug loop](../../vegajet-workflow-and-mri/references/fast-debug-loop.md) for paired MRI/clean tests.
- Report Raw M=1, MTP and prefill separately. Distinguish CLI `N/decode_ms` from `(N-1)`-step timing.
