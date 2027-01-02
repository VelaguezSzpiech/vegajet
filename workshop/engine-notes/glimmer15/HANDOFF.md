# Muse Glimmer 1.5 30B on 3x MI50: handoff (started 2026-12-22)
Owner's goal: 4 parallel sessions, up to 250k context each, about 200 tok/s EACH, using the DFlash-2 drafter. Also fast raw decode and prefill.
Correct output first. Playbook: same as Mistral 5 Nano (/srv/dev-bulk/builds/m5n: COMMON.md, LEARNINGS.md), Iron Rule before building, gpuq for the cards.

## Decisions
- Muse Ember is API-only; the owner approved Glimmer 1.5 instead (INT4 + INT4 DFlash-2 drafter, Meta, Apache 2.0).
- The owner wants the best quant for this rig: Haiku research running. Working choice: Meta's official INT4 (QAT). No new downloads without the owner's OK.

## Where
- Weights: /srv/ai/work/muse-glimmer-1.5/{int4,dflash2-int4}; resume and verify: ctl/download.sh; log: ctl/download.log ("ALL_VERIFIED" = done)
- Lane: neon/src (branch glimmer15/neon, from m5n/final-gate), neon/work. Tensor table: neon/work/inputs/tensors.tsv

## Numbers
- DERIVED, not measured: 13.7 GB of weights per step, 5.4 ms floor, about 185 steps/s raw. Four 250k global KV caches add up to about 1.65 ms.
- MEASURED: nothing yet.

- Quant: keep Meta's INT4. It reads the fewest bytes among the 4-bit formats and needs no table lookups; 3-bit codebook formats lose more in unpacking (T3 reached 49% of bandwidth here). Open doubt: Unsloth's KLD against BF16.
- Peer rules: tell the DeepSeek session before CPU jobs above 10 GB RAM; no reads from $MNT/ai-active during its timing runs; three-card jobs one at a time, start at or below 56 C, stop at 72 C, announce runs above 5 minutes.

## CPU reference (ref/)
- oracle.cpp: whole text model, official INT4 with INT8 activations and 4-bit global KV; selftest.cpp passes. draft.cpp: DFlash-2 replay, prints tokens/step for 2..16 rows.
- first_run.sh waits for ALL_VERIFIED, then answers 4 prompts and measures acceptance (out/). Results are UNREAD until noted here.
- polite.sh: 8 threads, nice 19, frozen while another session holds the cards. Use it for every CPU job (agreed with the DeepSeek session).
- Unsloth (published): official INT4 KLD about 0.067 vs 0.031 for its UD-IQ4_XS made from BF16; the page is unclear about the reference.

## Next
1. Read first_run results: is the text sane, and what is the acceptance? 2. Review Neon's forecast and kernels (neon/work/NOTES.md, STATUS). 3. TP=3 loader for the chosen kernel layout.
4. One-card kernel A/B, then twin parity against oracle.cpp. 5. Real weights on 3 cards. 6. Four sessions with DFlash-2, long context, prefill.

## Engine design decision (2026-12-22 09:07, derived, not measured)
- Engine worktree: `engine/src`, branch `glimmer15/engine` (from c9c9581). Neon keeps `neon/src`; do not edit each other's files.
- Global layers (13 of 52): split the KV cache by POSITION over the 3 cards, not by head. Every card scores all 32 Q heads
  against its third of the positions; the cards exchange per head {max, sum of exp, 128 partial values} and merge.
  4 x 250k: KV read 4.95 -> 1.65 ms per step (head split leaves both KV heads on the middle card);
  attention compute at M=16: 11.9 ms (heads, fp16) -> 10.6 (position, fp16) -> 5.3 (position, int8 dot4), all at peak rates.
  Merge payload is about 1.7 MB per peer and step at M=16 (0.25 ms at 6.85 GB/s, latency not included).
- Neon's FORECAST.md calls 250k "not reachable" on the basis of the head split and fp16 attention. That is NOT the proof the
  goal asks for: re-run the forecast with this layout, and only a measurement counts.

## 2026-12-22 09:30: thermal trip (caused by this lane)
- `glimmer15-stats` (32k prefill without pauses, builds before the guard) took card 0c's junction to 90.0 C (HBM 67): site guard TRIPPED, HOLD set.
  `gpuq recover` and `hold_diagnose.py --release` both refuse (thermal trip, stop flag). Needs the owner's yes for this one hold.
- Engine now pauses between steps at junction 82 C or HBM 68 C until 70 / 62 C (struct Heat). Builds build, build2, build3, build4 do NOT have it: use build4x or later only.
- Measured: global attention is not sparse. Of 256-key chunks at 8k real tokens, 89-100% are needed for all but 1e-3 of the mass. No V skipping.
- 09:30:29: hold released with the owner's approval in this chat (one hold only). Next jobs short, guarded builds only.

## 2026-12-22 09:50: state
- Commits on glimmer15/engine: sharded exchange (mix), plain attention default, speculation with DFlash-2 (output = plain greedy, acceptance = CPU drafter), 32-row product kernel, layer pipeline (`tools/glimmer15/vj_g15_pipe.cpp`, build with -DG15_RANKS=1, optional -DG15_ROWS=64).
- Results in engine/work/RESULTS.md. Waiting jobs: r7 (new kernels, stamps, drafter context on the cards), then pp (pipeline). Neon round 4: global attention for 250k (neon/work/prompt4.txt).
- Hypotheses to test with r7/pp: product kernel was latency bound (prefetch added); mix takes 23 us at one row (stamps say where); pipeline removes all exchanges, wanted for prefill >= 1500 tok/s and for swarms.

## 2026-12-22: retired by the user ("[quote removed]")
Work stopped, none of the five targets met. Best measured results at short context: raw 78 tok/s, DFlash-2 220 tok/s (1 session), 70 each with 4 sessions, prefill 700 tok/s (2048 tokens, pipeline), 32 sessions at 20 tok/s each. See engine/work/RESULTS.md.
4 x 200 tok/s at 250k was estimated out of reach but never measured. Queued jobs were cancelled before they ran.
Open if resumed: run neon/work/gattn_test.sh; compiled with the engine's k.sh, vj_g15_gattn fails the 64-VGPR gate (69-74); the --gattn / --offset options have never run.
Nothing was deleted: weights in /srv/ai/work/muse-glimmer-1.5, builds in /srv/dev-bulk/builds/glimmer15, branches glimmer15/engine and glimmer15/neon.

Later on 2026-12-22 the user said [quote removed]: the weights folder was deleted. Verdict and results: engine/src/docs/models/GLIMMER15_RETIRED.md (sources and SHA-256 for a new download are in it).
