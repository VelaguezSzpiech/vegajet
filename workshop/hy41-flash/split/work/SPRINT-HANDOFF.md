# Prefill worker handoff, 12-26 sprint (stopped by the coordinator: owner wants DeepSeek workers)

## Where
- Worktree /srv/dev-bulk/builds/hy41/split/long, branch hy41/split-long, from 2cb43c1a (engine_v21, 541.4 tok/s).
- Only change: new file ops/kernels/vj_hy41_prefill_long.hip (4 kernels, DRAFT: never compiled, never run, not wired in).
- Nothing built, no card run, no background processes. Nothing below is verified except by reading the code.

## Why prompts over 2048 are refused
- tools/hy41_prefill_engine.cpp:612-613 refuses context > kTopPositions (2048).
- Only the 12 sparse layers lack something: batched attention with index selection. core/hy41_prefill_bounds.hpp:278 and :292 refuse sparse past 2048.
- The batched prefill already writes what is needed: sparse cache, raw ring, pool keys (pre_index_store). Window layers have no limit I found.
- The decode list already scans from 2048: core/hy41_step.hpp:143-151. The engine's --decode-after steps share the caches (engine :466-485, :2173-2291).

## Plan for >2048
A. Tail mode, smallest (do first, also the on-card reference for B): prefill reads only min(n, 2048), the decode_after loop feeds the rest
   (:2181 already takes cs.tokens while dpos < n_real). Count of decode steps = n - 2048 + N. Same change in the dry run (:891-908), batches at :819 and :1782.
   Raise the limit at :612 to kMirrored (190464). Forecast about 140 tok/s beyond 2048 (ESTIMATE). Decode steps past 2048 in this program were never run.
B. Batched: in attention() (core/hy41_prefill_model.hpp about :264-308), for sp && pos >= 2048, replace "attend" + "latents" by:
   dense "index q" (x = attn.qr, w = L.ix_q_b, y = iq, rows 2048, flags kTokenMajor) -> pre_long_query (grid 1 x N) ->
   pre_long_score (ceil(((pos+N-1)/4)/256) x N) -> pre_long_pick (1 x N) -> pre_long_attend (nh x N, lat = attn.lat). "values" stays.
   Forecast 400-500 tok/s beyond 2048 (DERIVED, rough).

## Exact next steps
1. Compile the module (flags FAST in plain/work/v21/modcheck21.py, ROCm 6.4.1); add it to MODULES there; 4 lines "tiled" in ops/kernels/hsaco_gates.txt; check VGPR <= 64.
2. ModelBuffers: iq [N*2048], iw [N*16], score [N*context/4], sel [N*512], only when context > 2048.
3. core/hy41_prefill_model.hpp :43 and :132: size sp_waves and latent pieces with min(context, 2048); caches and keys (:153-155) keep the full context.
4. Four bounds rules in core/hy41_prefill_bounds.hpp (a kernel without a rule is refused). Old work/idx2048.patch no longer applies; its rules are a usable model.
5. Engine: kModules (:441) and want() (about :2308-2322) get the module and names; arena grows by the longer sparse caches (context x 1152 B x 12 layers).
6. List checks: check_counts (pass pos; sparse long layers: index q, long query, index score, index pick, long attend instead of attend, latents);
   check_pieces must accept "index q" (piece 512, flags token-major), else it dies on an unknown vj_hy41_pre_diag. Name the new attend "long attend" so check_attend/check_latents skip it.
7. CPU: dry run at context 2048 must stay as before (lists byte-equal to v21), then junk-memory stand-in replay, then card: same >2048 prompt through A and B, compare last logits.

## Traps
- "index store" is added with barrier=false (core/hy41_prefill.hpp:276): the first long kernel needs barrier=true or it can read keys too early.
- Dense needs rows in multiples of 64, so iw (16 rows, F32 ix_proj) is computed in pre_long_query, not by dense.
- Prefill qh/lat are [G][head][col][32 tokens]; decode kernels expect [token][head][col]. The decode kernels cannot be launched on the prefill buffers as they are.
- Card runs: lane prefill has NO-CARDS (merged-program fault). Auto mode refused a v21 run under lane plain as going around that block (HANDOFF.md).
  Ask the owner or coordinator before running any prefill build under another lane.

## INT8 / W4 / FP16 math (not started)
- Dense products: gfx906 v_dot4 is VOP3P with no DPP form (from memory, check the ISA doc), so vj_hy41_pre_diag (DPP row rotation) cannot just swap instructions.
  Needs a new kernel, an activation quantiser and a quality gate. ESTIMATE 1,844 -> about 1,600 us a token, far from 1,000 tok/s.
- Candidates to read (not read): vj_prefill_gemm_q8.hip, vj_prefill_dot8.hip in /srv/dev-bulk/vj-ds41-swarm/repo/ops/kernels.
- Experts: weights could go to int8 math from the IQ grid without re-quantising (ESTIMATE), but about 1,100 lines of kernels; not attempted.
