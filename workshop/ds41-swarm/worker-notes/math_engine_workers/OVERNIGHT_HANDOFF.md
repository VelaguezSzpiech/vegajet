# Overnight run, started 2026-12-22 01:43 (coordinator: Claude session "DS41")
Goal from the owner: raw decode about 100 tok/s; draft head about 3x on prose (Tencent publishes 2.97x for DFly2 on DeepSeek-V4.1-Flash).
Owner approval for this night only: release GPU holds with the safe tools; reboot with `agent-reboot request` if the cards are stuck.

## Restart after a reboot (commands start over)
- Full-speed set: `cd w5_dense_trunk_neon && ./run_wob.sh raw_m1_base raw_m1_wob_live0s raw_m1_wob_live0 raw_m1_wob_live1 raw_m1_base`
- Judge: `cd w10_race && python3 -u -B judge/judge.py`; Astra: `w10_race/run_astra.sh`; Neon: `w13_gu_hdr/run_neon.sh`
- Original-model test: `w8_original_teacher/run_cpu.sh`
- Opus agents: folders w11_dfly2 and w12_verify (their reports and scripts are there)
- DFly2 head: /srv/ai/work/ds-v4.1-flash-dfly2-b6, check with `sha256sum -c SHA256SUMS`

## State
- Raw base: 65.3 tok/s (15.3 ms/token), measured twice tonight.
- raw_wob_mega: 47.7 -> 36.4 us on one card, exact (w10_race/claude/k, version 6). Full speed not measured yet.
- Verify pass: M1 18 ms, M4 23.3, M6 about 29; prose accepts 0.80 extra tokens per step (measured earlier).

## Update 02:05 (2026-12-22)
- Engine copy `w5_dense_trunk_neon/work/build-gpu/vegajet_wob3` knows `raw_wob_mega_v2` (v6) and the merged `raw_wob_stage0_v2` (v7: act_bridge inside). Set queued: `w5/run_wob.sh raw_m1_base raw_m1_wob_live0 raw_m1_wob_merge0 raw_m1_base raw_m1_wob_live0s raw_m1_prof raw_m1_wob_merge0p`. No full-speed result with new kernels yet.
- One-card test of v7: `w10_race/claude/diag/frame.sh v7` (not run on a card yet).
- New lever `w16_dataflow`: expert chain (gate/up, bridge, down, shared, combine) without packet barriers, steps wait on counters in card memory. `card.sh ./flow out/` (5 steps) or `./flow out/ 3` (3 steps). Not measured yet.
- Agents: w10 Astra (big kernel), w13 Neon (gate/up), w14 Astra (down_h128, baseline corrected), w15 Opus (attention), w12 Opus (verify), w11 Opus (DFly2).
- DFly2 head downloaded and verified in `/srv/ai/work/ds-v4.1-flash-dfly2-b6` (not yet moved to `/srv/ai/models`).

## Update 02:50, 2026-12-22
- MEASURED, full speed: base 15.789 ms = 63.3 tok/s; new big kernel v6 (live0) 14.705 ms = 68.0 tok/s, outputs identical.
- 925 MHz card: false alarm. About 923 MHz is the idle clock; under load all three cards ran at about 1650-1710 MHz.
- 02:47:42 safety HOLD "[quote removed]" during a three-card job. The limit is 75 C memory temperature or a changed power cap; the caps read 200 W afterwards. hold_diagnose.py failed its check. NOT released: needs the owner's yes for this hold.
- UNTESTED: VJ_CODE_VRAM=1 (kernel code in card memory), engine work/build-gpu/vegajet_wob4, run with w5_dense_trunk_neon/run_set.sh codeA raw_m1_code0 raw_m1_code1 raw_m1_wob_code_merge0.
- DFly2 acceptance on our pack (offline, CPU): prose 2.249 tokens/step against DSpark 1.749; code 4.011 against 3.185. No speed figure yet.
- OPEN FAULT: raw and speculative greedy output differ on prose_bench_raw. Cause unknown; the verify agent is on it.
- Launches without a barrier do not overlap (one card, no gain): dead end as built.

## Update 03:16, 2026-12-22
- The hold was released by the Nano session with the owner's approval.
- MEASURED, full speed, one run each, same slot: VJ_CODE_VRAM=1 (kernel code in card memory) 15.729 -> 10.227 ms = 63.6 -> 97.8 tok/s, outputs identical on 6 prompts, peak memory 57 C. Engine work/build-gpu/vegajet_wob4, patch scratch/kfd_runtime.flow.cpp.
- Queued: codeB (merged kernel; merged kernel + attention v2 pair), codeC (repeat of code1; v6 kernel), all with code in card memory.
- Speculation fault comes from the engine's live state in the verify step (restart from the same text is correct). Cause still open.

## Update 03:43, 2026-12-22
- MEASURED, full speed, one run each, outputs identical to the old setup: merged kernel + code in card memory 9.406 ms = 106.3 tok/s; plus attention v2 pair 9.136 ms = 109.5 tok/s. Peak memory 57 C.
- FAULT, open: raw decoding itself is sometimes wrong (prompt pass, prose position 76/78, CPU margin 12+ logits). "Identical outputs" above means identical to an engine that has this fault. The 82.8% score against the original also used engine logits, so it may be affected.
- Queued: codeC = repeat of the best arm, then launch queue in card memory, then launch queue + cached arguments.

## Update 04:05, 2026-12-22
- FAULT FOUND (measured by the verify agent, confirmed in source): the engine never applies attn_norm.weight in all 40 layers. rmsnorm_absorb folds it into wq_a/wkv and tells the kernel to skip it (norm_w = 0), but the 4-bit upload (fp8_block_w4, used for VJ_DS41_TRUNK_ALL_W4 / QKV_W4) has no parameter for it. Same code in the live repo. Not yet proven to be the only cause of the wrong tokens.
- The 82.8% quality score was taken with this fault (its server log shows the 40 absorbed norms, and TRUNK_ALL_W4=1).
- Workaround, no code change: VEGAJET_NO_RMSNORM_ABSORB=1.
- Queued in order: codeC, w17_quality_fixed/run.sh (rescore against the original), codeD (corrected baseline, then the fast setup with the weight restored).

## Update, 2026-12-22 (after 04:05)
- PROVEN on three cards for the tested prompts: VEGAJET_NO_RMSNORM_ABSORB=1 fixes the wrong tokens at pos 76 and 78 (9 of 9 restarts right, 4 were wrong before). The 8-bit trunk, where the fold works, is also right.
- OPEN: at pos 78 the card's stream still differs from the CPU reference (token right). Possible 4-bit rounding or a second fault.
- The verify agent is building the permanent fix as a patch (refuse the fold where the upload cannot apply it, and fail loudly).

## Update 04:18, 2026-12-22
- Repeat of the fast setup: 9.291 ms = 107.6 tok/s (first run 9.136 ms = 109.5), outputs identical to the old setup. Both WITHOUT attn_norm.weight.
- Restoring the weight by switch fixes raw decoding only; the verify and multi-token prompt paths still give wrong tokens. The verify agent is on that.
- w18_combined/: separate engine with the permanent raw fix (absorb_fix.patch), code in card memory and the attention lane moves (VJ_DS41_ATTN_DPP). Builds, passes the launch gate and the CPU test, not yet run on the cards. Run: run_set.sh fixA raw_fix_base raw_fix_fast raw_fix_fast_dpp.
- DFly2 draft: 10.79 ms on one card, but that version was wrong (fixed since, retest queued).

## Update 04:30, 2026-12-22
- Launch queue / cached arguments in card memory: no gain (104.8 and 105.6 against 107.6 tok/s), left off.
- CPU test by the DFly2 agent: leaving attn_norm out does NOT bring the CPU closer to the old engine logits (technical 82.3% without, 85.5% with; prose equal). So the missing weight does not explain all of the engine-against-CPU disagreement; a second cause is possible. quality-fixed (queued) decides.

## Second fault, 2026-12-22 (about 04:40)
- MEASURED: the batched prompt pass (default in the speculative setup) writes wrong attention cache rows from layer 2's output on, position 3 onward; the last prompt token and the verify rows are right. Raw decode uses VJ_DS41_PROMPT_SEED_BATCH=0 and is not on this path. Suspect: compressed attention in layer 2, not proven.
- Possible workaround for speculation, untested: VJ_DS41_PROMPT_SEED_BATCH=0 together with the norm fix.

## Second fault, cause (about 04:45)
- In the batched prompt pass below position 512, VJ_DS41_SKIP_IDX_SHORT drops the launches that write the compressed-row selection list, but the one-row attention kernel still reads it, so every batched row reads compressed row 0. Evidence: source plus CPU recomputation at layer 2 (always-row-0 error 0.055, correct selection 0.403). Card proof queued.
- Fix: w12_verify/fix/prompt_sel_fix.patch, on top of absorb_fix.patch. Building, not run.
- quality-fixed failed once at startup (free RAM under 40 GiB); it now retries. fixA (speed of the fixed engine) is on the cards.

## Update 04:55, 2026-12-22
- MEASURED, fixed engine (w18_combined, attn_norm restored), one run each: old setup 65.2, fast setup 110.4, fast + lane moves 109.3 tok/s; outputs identical. BENCHMARKS.md and PRODUCTION_STATUS.md updated.
- PROVEN on cards: the batched prompt pass is the source of the large cache error (layer 3: 0.40 -> 0.06 with PROMPT_SEED_BATCH=0).
- OPEN: with correct caches, speculative and one-token text still differ in 3 of 4 multi-token restarts (pos 78). Either rounding at a sensitive position or a further verify-pass fault. Do not count speculative text as right.

## Quality verdict with the norm restored, 05:10, 2026-12-22
- MEASURED against the original on the same 4,096 tokens, only change VEGAJET_NO_RMSNORM_ABSORB=1: top-1 agreement 82.8% (unchanged), KL 0.381 (was 0.399). Code 90.8%, prose 96.0%, multi-turn chat 73.3%, technical 71.1%.
- So the missing weight is not what costs the quality. Below the owner's ~90% bar. Keeping or retiring the model is the owner's decision; do not retire it autonomously.
- Raw texts read by the coordinator: code fine, German breaks into English after a few words, science text wrong. A CPU check on those exact texts is running.

## Where the quality is lost: the pack (05:13, 2026-12-22)
- MEASURED on the same 4,096 tokens against the original: pack on the CPU without our engine 83.7% top-1, KL 0.367; engine with the norm restored 82.8%, KL 0.381. The engine costs about 0.9 points; the rest is the pack (pruned experts and low precision; not separated). Script: w17_quality_fixed/score_cpu.py.
- Open question to the owner: replace with a full DeepSeek with RAM offload, or keep optimizing this one.

## First DFly2 engine result (2026-12-22, after 05:15)
- MEASURED, one run, ctx 32768, fixed depth 5: draft 5.4 ms, verify at M=6 about 24 ms, round about 30 ms. Prose 126.5 / 57.4 / 75.6 tok/s, code 157.2 / 166.4. Raw on that agent's binary 90.7-92.5 (its binary lacks the merged kernels; ours does 110). Acceptance provisional: all five texts leave the raw text early.
- With both speculation patches, the known bad spots are right (cut76-79; pos 78 40 of 40). One near-tie split left.
- Next: depth curve and adaptive depth (DFly2 agent), text comparison on all prompts (verify agent), faster verify kernels in w19_verify_fast (agent ad82a45ca4092af68).

## DFly2 against raw text, first differences (05:35, 2026-12-22)
- CALCULATED from CPU logits: all 5 first differences are near ties (margins 0.07-0.88), both tokens are the CPU's top two; CPU prefers DFly2's token in 4 of 5. Only the first difference per text is covered.
- STILL OPEN: the pos 78 error with PROMPT_SEED_BATCH=0 (CPU margin 14.9, so not a near tie). Noise test and run m78s pending.

## Corrected DFly2 acceptance (05:40, 2026-12-22)
- MEASURED on the CPU head over the 13 corrected raw texts, depth 5: prose 2.174 tokens/step (552 steps), code 4.204 (186). Old faulty texts: 2.249 / 4.011.
- CALCULATED: 2.174 is the ceiling for average prose speedup with this head on this pack, even if drafting were free and a check cost the same as one raw token. So 3x on average prose is not reachable with it.
- Merged draft kernels: same output as the unmerged ones on one card (1736 of 1767 slots equal to the CPU for both). Speed to be judged in the engine. Depth run (1-5) queued.

## Raw decode, time per kernel on the fixed fast engine (05:39, 2026-12-22)
- MEASURED, card 0, profiling on (9.335 ms per step; overall 85.6 tok/s with profiling, not a speed to quote). Source: w18_combined/live/fixP-1-raw_fix_prof/server.log.
- ms per token: merged big kernel 1.734; routed gate/up 1.166; shared gate/up 0.992; dual 0.814; csa 0.787; routed down 0.667; chain 0.661; combine 0.634; wo_a 0.620; head 0.242; trunk_b 0.242; index 0.221; gu_bridge 0.202; trunk_sk 0.145; rest about 0.21.
- No single big lever left; next raw candidate: merge shared gate/up with combine (1.63 ms together). Agent ad82a45ca4092af68 has it after the verify work.
- Its w19 build touched CMake files in w18_combined/work/build-gpu; binary hash unchanged (c2e9bbed...), rebuild there untested.

## Speculation sweep with both patches (2026-12-22, after 05:40)
- MEASURED, predictions with a reference margin above 3: with prompt cache 2 wrong of 205 (17 of 214 before, norm switch only); without prompt cache 0 of 120, run cut off at the time limit.
- Both errors are pos 78. Pos 78 was right in 12 other passes with the cache. Not proven equal to raw yet. Lead (unproven): compressed row at layer 20 left over from rejected drafts.
- Lead ruled out for cut78 (measured, rank 0): the wrong pass is the first after the prompt and all stored rows for positions 0-77 are byte-identical to the one-token run. Not directly tested for the two sweep errors (no dump). Left: rounding inside the pass (noise test running) or same-pass drafts leaking into row 0 (m78s queued).

## Merged shared-expert kernel, and verify baseline (2026-12-22, about 06:00)
- MEASURED, one card, exact, 44 registers: M=1 shared gate/up + combine in one launch 36.0 -> 24.1 us per layer. CALCULATED 0.48 ms per token, which would be about 8.6 ms = 116 tok/s. Not in the engine yet, waiting for real peers not included. w19_verify_fast/k/sm1.hsaco.
- Same kernel for verify: M=2 29.3 -> 24.1, M=4 35.6 -> 30.6, M=6 41.9 -> 36.0 us.
- MEASURED verify baseline, one run: M=2 12.5-13.0 ms, M=5 19.5, M=6 20.3 (the DFly2 agent's own binary: about 24 at M=6). Largest at M=6: routed gate/up 94.9, routed down 57.5, wob_ar 50.5, wo_a 39.1 us per layer.

## DFly2 depth curve (2026-12-22, after 06:00)
- MEASURED, one run, DFly2 agent's engine, ctx 32768: depth 1-5 draft 3.03/3.61/4.19/4.78/5.37 ms; verify 14.15/16.75/19.49/22.11/23.86 ms. Merged draft kernels gave nothing in the engine (5.37 against 5.38-5.45).
- CALCULATED adaptive depth, tuned on one half and reported on the other: prose 92.6 and 103.6 tok/s (best fixed depth 90.3 and 99.1), code 150.2 and 148.8. Raw bar is 110.4 (measured, w18_combined), so prose loses for now, code wins.
- Next: drafter on the fast engine (verify 12.5-13.0 ms at M=2 there), and a policy that takes a plain raw step when the head is unsure.

## DFly2 on the fast engine, forecast (2026-12-22, after 06:10)
- CALCULATED, two halves: prose adaptive 101-113, with raw step 103-114, with raw step and pause 105-115 tok/s; code 150-166. Raw 110.4 measured. So prose is about break-even; 3x is out of reach.
- Engine copy w11_dfly2/engine_fast (raw and verify plans in one engine) is compiling; not run yet. Risks: card memory (7.6 MiB free on card 2 last time), raw may be slower with MXFP4 keys on.

## Speculative against raw text, all prompts (06:10, 2026-12-22)
- MEASURED, both patches, up to 128 tokens: identical on 1 of 10 prompts. First difference at tokens 10, 4, 8, 0, 21, 32, 13, 4 (prose) and 9 (code). prose3 differs on the first token, so from the prompt pass. CPU margins being calculated; near tie or fault is OPEN. Speculative speeds stay provisional.
- MEASURED: with PROMPT_SEED_BATCH=0 the verify pass gets pos 78 wrong at M=1, 2, 3 and 4 (2 identical repeats each); one-token mode is right on the same stored state. Ruled out: drafts, leftovers of rejected drafts, a race, Engram rows, M-specific kernels. Left: verify kernels compute differently from one-token kernels. Next: layer-by-layer and kernel-by-kernel bisection at M=1.

## Big verify launch, and engine test of the raw merge (06:20, 2026-12-22)
- MEASURED, one card, peers local, us per layer: wo_b + exchange + hc_post + collapse + router + groups + frame + shared pack in one launch: M=2 80.2 -> 47.7, M=3 85.5 -> 60.0, M=4 92.3 -> 64.0, M=5 97.0 -> 76.2, M=6 99.5 -> 80.4. CALCULATED 0.8-1.3 ms per pass. Results match except exchange flags in tile slots 40 and up (explained, check pending). Being wired in, default off.
- Raw shared mega M=1: engine built, test NOT run. Iron Gate refused because the sources changed after the build; waiting for a frozen copy. My test folder: w20_raw_mega (arms raw_sm_off, raw_sm_on; paths must point at the frozen copy).
- MEASURED (06:20): at pos 78 the verify path drifts from the one-token path slowly up to layer 20 (0.18), then jumps to 0.67 at layer 21 and 1.19 at layer 22; pos 77 stays at 0.03-0.08. In the original (calculated) that token's norm rises 124 -> 6716 at layer 21; with card arithmetic it stays near 100. CPU noise test shows no jump at a similar difference so far, which speaks against plain rounding. One run with 12 kernel-swap arms is queued to settle it. prose3 split: raw margin 0.11.
- DFly2 fast engine: first launch exited at startup (06:16), agent is rebuilding; cause not known to the coordinator yet.

## Kernel-swap test, disk (after 06:30, 2026-12-22)
- MEASURED: pos 78, M=1, 13 arms (2 controls), each switching one kernel family: all still wrong ("\n"). NOT yet confirmed that every switch took effect, so no family is cleared.
- /srv/dev-bulk fell to 2.4 GB at 06:27, now about 16 GB. Verify dumps live in /srv/ai/work/w12_verify_live, the old w7 score dumps in /srv/ai/work/ds41-logit-dumps (links left in place).

## The pos 78 "wrong word" is probably not a fault (after 06:35, 2026-12-22)
- CALCULATED: the original model in its own FP8 arithmetic tips either way at pos 78. Run A: spike from layer 21, "\n". Run B: no spike, "3". The runs seem to differ only in length and thread count. From layer 22 on the verify pass follows run A (0.15-0.09), one-token mode does not (1.58-1.67).
- So the earlier pos 78 error counts (2 of 205, 17 of 214, m78) were measured against one side only.
- The 13 kernel-swap arms are VOID: all bit-identical to the control.
- Not closed: a shorter CPU noise test at the measured difference, after the nine text margins (layer 17 of 40). Shared raw kernel test wob-sm and verify19-prof2 are queued.

## Raw decode 115 tok/s (06:54, 2026-12-22)
- MEASURED, off/on/off/on in one card slot: 9.129 / 8.733 / 9.166 / 8.686 ms = 109.5 / 114.5 / 109.1 / 115.1 tok/s. Merged shared-expert kernel, VJ_DS41_RAW_SHARED_MEGA=1. Gain 0.44 ms (0.48 calculated from one card). Text identical to the earlier 110 tok/s run on 6 of 6. Peak 58 C.
- Best engine now: w19_verify_fast/frozen/fb8f70db; arms in w20_raw_mega. BENCHMARKS.md and PRODUCTION_STATUS.md updated.

## Verify kernels in the engine, first try (06:58, 2026-12-22)
- MEASURED but NO VERDICT (verify19-prof2): the big merged launch never became active, and the run stopped itself at 72 C. Baseline wait per pass M=2 12.15, M=3 14.09, M=4 16.09, M=6 19.30 ms; with shared mega + older wob_moe + folded router 12.47 / 14.24 / 16.24 / 19.97 ms. Submission mode differed between arms, so not comparable. Texts identical.
- Next: verify19-prof4 with a warm-up, baseline first and last, and a message when a merge is skipped.
- DFly2 fast engine: the 06:16 launch failed because it was built CPU-only; rebuilt, alternation check queued. Probability head on one card: same stop decision as the CPU in 98.7%.
- DFly2 alternation check (about 07:00): refused itself at setup, no result. Cause: raw and verify flag sets were merged (583 raw launches instead of 543). Fixed in w11_dfly2/engine_fast and engine_f2 (engine_f2 = rebased on frozen/fb8f70db with RAW_SHARED_MEGA); rebuilding. Asked the agent to check engine_f2 directly.

## Verify kernels, second three-card run (verify19-prof4, 2026-12-22 after 07:10)
- MEASURED, one run, texts identical, peak 70 C. GPU wait per pass, baseline -> all active merges: M=2 12.5 -> 12.47, M=3 14.5 -> 14.22, M=4 16.5 -> 16.25 ms. So the small merges save 0.1-0.25 ms.
- Big merge WOB59 NOT ACTIVE again: buffers are probably more than 8 GiB apart and the packet stores 32-bit distances. Fix is being tested on one card.
- Distinct experts per layer: M=2 9.8 of 12, M=3 12.6 of 18, M=4 15.8 of 24; each is already loaded once.
- DANGER (code reading, not run): VJ_DS41_FUSE_ATTN_CHAIN must never reach a verify plan. It is single-token, and in single-slot mode the rejected rows in the 128-row window would not be restored. FUSE_ATTN_PRE is correct there but pointless.
- Dead end: shared mega + next prep step in one launch, slower on one card (M=4 54.3 against 50.6 us).

## Nine text splits, CPU margins (2026-12-22, after 07:20)
- CALCULATED, raw token minus speculative token, original FP8 / card arithmetic: prose0 -0.11/-0.45, prose1 -0.72/+0.34, prose2 +2.40/+0.56, prose3 -1.19/-0.78, prose4 -0.80/+1.97, prose5 -0.74/-0.40, prose6 -1.31/-1.92, prose7 -0.08/+0.07, code +1.30/+0.15. Negative = the CPU prefers the speculative token (FP8: 7 of 9).
- Near ties: prose0, 1, 5, 7. OPEN: prose2, 3, 4, 6, code. At no split do both references prefer raw's token by more than 1. The distance between the verify and one-token paths in logits is not measured yet; one short run asked for.

## First fair DFly2 speeds (w11_dfly2/engine_f2, 07:35, 2026-12-22)
- MEASURED, one load, ctx 32768, up to 300 tokens; story / German / CSV code in tok/s: raw 104.4 / 105.8 / 106.7; fixed depth 2 82.4 / 99.9 / 152.9; adaptive + raw step 98.9 / 101.2 / 182.4; adaptive + raw step + pause 98.7 / 125.9 / 189.9.
- Correct: draft-then-raw equals raw byte for byte on 3 of 3; 7833 ring rows restored, 0 wrong; attn_chain refused in the verify plan. OPEN: arms with verify leave the raw text at byte 52-124; margins pending.
- Raw is slower in this engine than alone (104-107 against 114.8); cause not tested. Verify 14.1/16.4/19.4/21.4/22.6 ms at M=2-6. Adaptive drafting 3.1-6.0 ms.
- CALCULATED on held-out halves: pause policy prose 102-109, code 142-155, against raw 107. Next: 8 prose and 2 code texts live, thresholds fixed beforehand.

## What could still speed up DFly2 (2026-12-22, after 07:40)
- CALCULATED on 13 captured texts (tuning half included, compare rows only), prose / code tok/s: now 105.7 / 155.1; draft submitted ahead 104.4 / 156.9; card decides 106.6 / 158.1; raw step at 8.71 ms 110.1 / 156.2; verify 1 ms cheaper 107.3 / 160.2; last three together 112.1 / 164.4. Raw alone: 114.8. So prose stays below raw alone even with all of them. Draft-ahead and card-decides are not built.
- Queued: live comparison on 10 texts, then raw-only loads of engine_f2 with both key formats.

## Distance between the raw and verify paths (2026-12-22, after 07:50)
- MEASURED, 10 prompts, 41 fixed positions each: verify's final rows are bit-identical for M=1, 4 (all row positions) and 6 at 410 of 410. So row number and draft count do not change the result.
- Verify against raw, 401 ordinary positions: margin shift median 0.31, p90 0.86, max 3.1, mean -0.018 +- 0.030 (no lean); top word changes at 25 of 401 (6.2%). Switching only the prompt pass gives the same size (median 0.32, p90 0.90).
- Raw margins at the nine splits: 0.26 0.09 0.49 0.12 1.81 0.02 0.73 0.01 0.53. Eight are below the p90 shift; prose4 (1.81) is above it but below the maximum.
- OPEN: at four splits (prose2, 4, 5, code) verify with fixed tokens does not predict what the live run wrote. Either the last prompt token goes through the one-token step, or state is left after rejected drafts. Run "replay" (bit for bit) decides.

## Big verify kernel works: 0.8 ms less per pass (07:55, 2026-12-22)
- MEASURED, verify19-prof5, baseline/on/baseline/on, whole passes, texts identical, peak 69 C: M=3 14.48 / 13.63 / 14.49 / 13.62 ms, M=4 16.47 / 15.67 / 16.46 / 15.69 ms; all merges 13.46 and 15.55 ms (one run). 240 of 240 launches replaced.
- Engine: w19_verify_fast/frozen/53e89f07 (LAUNCH_READY). Switches: VJ_DS41_VERIFY_WOB_MOE_FUSE=1, VJ_DS41_FUSE_ROUTER_GROUPS=1, VJ_DS41_VERIFY_WOB59=1, VJ_DS41_VERIFY_SHARED_MEGA=1.
- Routed gate/up + down is bound by unpacking the 3-bit weights and arithmetic, not by card memory (weights from cache: only 10-12% faster). Merging does not help there; raw gate/up + bridge + down in one launch is exact but slower (54.5 against 48.2 us).
- Verify kernel work ends here; the agent goes on with raw M=1 attention launches.
- DFly2 on engine_f2: always-raw arm = raw text on 3 of 3 again; arms with verify leave it at token 9-32, CPU gaps between -1.13 and +1.42 at 5 places, neither side consistently preferred. Raw text agrees with the CPU top word at 90.9% of 660 tokens. Live comparison on 10 texts is running; engine_f3 (53e89f07 + drafter) is building.

## Kernel agent, final report (after 07:50, 2026-12-22)
- Best engine: w19_verify_fast/frozen/53e89f07. Raw: VJ_DS41_RAW_SHARED_MEGA=1 with VJ_DS41_FITQ_COMBINE_PAIR=1. Leave VJ_DS41_VERIFY_SHARED_PRE off.
- Dead ends, MEASURED on one card, us per layer, output exact: raw chain + csa 61.05 -> 63.70 (pos 48) and 81.54 -> 89.59 (pos 300); raw gate/up + bridge about 48.8 -> 52.4; gate/up + bridge + down 48.2 -> 54.5. Pattern (not proven): merging wins when short steps join one heavy launch, loses when two heavy steps share one.
- Next tests, CALCULATED: reorder the bits of the 3-bit weights 0.16-0.2 ms per raw token, no extra card memory, conversion while loading; fold micro_rms into verify 0.12-0.2 ms per pass; raw wo_a + wob up to 0.16 ms, risky.

## DFly2 live comparison on new texts (engine_f2, 2026-12-22, about 08:00)
- MEASURED, ctx 32768, up to 300 tokens, thresholds fixed beforehand, 7 of 10 texts complete. Mean tok/s, prose (5 texts) / code (2): raw in this engine 104.7 / 107.9; fixed depth 2 87.9 / 130.9; adaptive + raw step 94.6 / 156.2; + pause 108.1 / 162.5.
- Pause policy against raw per text: story 98.8 (103.1), advice 100.9 (102.3), train 107.1 (103.5), essay 112.1 (105.9), german 127.5 (108.6), csv 190.4 (105.2), sql 134.5 (110.5). Prose x1.04 (0.96-1.17), not a proven gain; below 114.8, raw alone at ctx 1M. Code x1.51.
- Without the merged verify kernels. Both loads were stopped by our 72 C guard on card 2; at most 3 texts per load from now on. Next: raw-only key format test, then engine_f3 with the merges.

## Speculation leaves nothing behind (replay run, 2026-12-22, about 08:15)
- MEASURED: live speculative requests and the same tokens without rejected drafts give bit-identical final rows at 1183 of 1183 positions, 10 of 10 prompts, 563 rejected drafts, M from 1 to 12. So with both patches speculative text = the greedy text of the verify path. It differs from raw because the verify pass and the batched prompt pass use other arithmetic.
- Pos 78, CALCULATED: the original model is unstable there (1 of 15 noisy runs tips, and two clean runs disagree). With emulated card arithmetic 0 of 15 tipped, so the card's own tip is not reproduced.
- Last open point: is verify as close to the original as raw at the 401 positions? CPU run at layer 18 of 40.

## CORRECTION: 115 tok/s mixes first passes and repeats (08:25, 2026-12-22)
- MEASURED, same w20 receipts split up: first pass 110.5 tok/s (prose 106.1, code 110.6, repeated text 115.0), repeat 119.6. Old setup first pass 64.1, repeat 66.3. Kernel comparisons stay valid (same mix in every arm). BENCHMARKS.md corrected.
- MEASURED (DFly2 agent, ctx 32768): key format, second plan and drafter are NOT why raw looks slower there (9.70/9.21/9.51 against 9.73/9.53/9.50 and 9.71/9.61/9.62 ms, same text).
- SUSPECTED: Engram rows from the SSD on first passes. Test queued. If so, reading them earlier could save about 0.7 ms per token on new text (calculated from the gap).
- For DFly2 the fair raw bar on new text is about 105-110, not 115.

## DFly2 with the merged verify kernels passes its checks (engine_f3, 2026-12-22, about 08:35)
- MEASURED: 9 of 9 texts byte-identical to engine_f2, always-raw = raw on 3 of 3, 7833 ring rows restored and 0 wrong, merges active for M=2-6, peak 65 C. Speed not measured yet (the ring check slows every pass by about 12 ms).
- From the code: the Engram rows for layers 1 and 14 depend on the current token and the 3 before it. On a miss the raw step is cut into three parts, and the cards run empty at each cut. Test queued, then the 10 texts, then the quality score.

## Why new text is slower: Engram reads from the SSD (08:45, 2026-12-22)
- MEASURED, raw only, ctx 32768, 6 texts twice, 1085 steps per pass: first pass 9.73 ms (102.8 tok/s), repeat 8.79 ms (113.8). Difference 0.94 ms: Engram host work +0.61, upload +0.47, GPU wait -0.16. About 82 SSD reads per token. Wait for layer 1 0.55 ms on average, layer 14 0.07 ms.
- Layer 1 rows are ready 1.19 ms after the request but needed after about 0.5 ms. Row ids need the current token.
- To test: ask for layer 1 before layer 14 (switch exists); keep the scales in main memory (halves the reads, RAM need unchecked); prefill the 8 GiB row cache; fetch ahead from the first draft token. Also: every step runs in 3 parts even when fully cached (single submission 0 of 1085), cause unknown.
- Single submission is blocked by VJ_DS41_SEEDED_RAW_FAST_REPLAY=0 in our raw flags; reason for the 0 unknown. ESTIMATED saving 0.02-0.3 ms per token. Scales in RAM: VJ_DS41_ENGRAM_PRELOAD_SCALES=1, 5.72 GiB taken from the 8 GiB row cache. Both to be tested in one set (baseline / scales / single submission / baseline). Layer 1 before layer 14: dropped (reads are already sorted that way).
- Engram files (2 x 95 GB) are on a SATA SSD with NTFS. Free: / 117 GB, /srv/dev 143 GB (no model files allowed there). Drive comparison is running; a move is the owner's decision.
- CORRECTION: the engine does not read Engram from the SATA drive. VJ_DS41_ENGRAM_DIR points at $MNT/ai-active/models-engram (INTENSO NVMe, NTFS). The files on $MNT/h are a second copy. Comparison now: INTENSO against the 970 EVO Plus (ext4).

## Reordered 3-bit weights: dead end (2026-12-22, about 09:00)
- MEASURED, one card, exact, us per launch, deployed / direct read of the present layout / reordered bits: M=1 28.4 / 27.3 / 30.2-31.2; M=2 49.2 / 49.4 / 52.8; M=4 80.8 / 89.2 / 92.8. Norms inside the Q/KV launch at M=4: 28.0 -> 64.5. Both dead ends.
- Left out: direct read at M=1 (w19 k/gd36.hsaco, k/dd40.hsaco) saves about 1.7 us per layer = 0.07 ms per token (calculated). Take it only with a future raw build; it needs 4 readable guard bytes before the weights.
- Kernel agent finished, nothing of its own running.

## Drive comparison for the Engram reads (08:35, 2026-12-22)
- MEASURED, 600 batches of random 4 KiB direct reads, two rounds, median ms: Samsung 970 EVO Plus (ext4) 41 reads 0.40 / 0.41, 82 reads 0.58 / 0.59; INTENSO (NTFS, in use) 41 reads 0.99 / 0.85, 82 reads 1.89 / 1.30. The engine needs the layer 1 rows after about 0.5 ms.
- CALCULATED: layer 1 file (95 GB) on the Samsung and layer 14 left on the INTENSO could remove most of the 0.55 ms layer 1 wait on new text. / would drop from 117 to about 22 GB free. Asked the owner; NOT done. Tool: scratchpad rr.c.
- OWNER DECISION (2026-12-22, about 08:40): do not switch drives for the Engram files; a few tok/s are not that important right now; explore other, more efficient ways first.

## Ways to cut the Engram wait without moving files (08:45, 2026-12-22)
- MEASURED on the drive in use (INTENSO), median ms, two rounds: 82 reads 1.82 / 1.31; 41 reads 1.06 / 0.86; 20 reads 0.66 / 0.68. Reads of 512 B instead of 4 KiB: no clear gain.
- Plan: scales in RAM (41 -> about 20 reads per layer) + read layer 14 only after layer 1 is done (split submit is limited to n_pos > 1 in vj_engram_t0_prefetch.cpp). Layer 1 would then have about 20 reads in flight instead of 82.

## Verdict: speculative text is proven harmless on the tested prompts (08:50, 2026-12-22)
- MEASURED with both patches: bit-identical to the verify path without rejected drafts on 10 of 10 prompts (1183 rows). Differs from raw on 9 of 10 prompts because of other arithmetic.
- Closeness to the original FP8 model, 401 positions: raw 89.0% top word, KL 0.084; verify 90.5%, KL 0.073: equally close. Covers 10 prompts of about 40 tokens; not a benchmark score.
- Open: pos 78 flip not reproduced with emulated card arithmetic; prose4 fails the strict margin rule but is bit-identical in the replay.
- Regression test from now on: speculative against M=1 verify output, must be bit-exact.
- To merge: w12_verify/fix/prompt_sel_fix.patch (applies to w18; w18 plus this patch not built yet).
- NEXT LEVER: old DSpark head with the 32k draft shortlist off: prose 70.6 -> 82.8 tok/s, chat 56.9 -> 60.9, MEASURED on the unfixed, slower engine. To be repeated on frozen/53e89f07.

## Lead: verify probably reads Engram rows one token at a time (09:00, 2026-12-22)
- From code and flags, NOT measured: with our verify flags the batched reader is off, so a verify pass waits for the rows token by token, up to 6 times at M=6. Test, no build: VJ_ENGRAM_VERIFY_BATCH_PREFETCH=1, then plus VJ_DS41_ENGRAM_SPLIT_SUBMIT=1. Moved ahead of the raw Engram arms.
- VJ_DS41_ENGRAM_SPLIT_RAW=1 (layer 1 before layer 14 in raw) is built in w11_dfly2/engine_f2, unit test passes, not run on cards.
- The built-in DSpark head on frozen/53e89f07 without the 32k shortlist: agent a9cb388323b7a03db, folder w21_dspark.

## DFly2 with merged verify kernels, 6 of 10 texts (engine_f3, 08:41, 2026-12-22)
- MEASURED, first pass, same load, order alternating, tok/s raw -> pause policy: story 105.0 -> 99.0, advice 105.0 -> 100.0, train 104.9 -> 108.1, essay 102.5 -> 104.9, german 105.2 -> 125.8 (mean 104.5 -> 107.5, x1.03, not a proven gain); csv 111.3 -> 166.7. Verify 14.0/16.5/19.8/22.5/23.6 ms at depth 1-5: the 0.8 ms gain of the merges is not visible.
- Waiting for main memory: the Nano session's wire2.py holds 24 GB (time limit 25 min). Then: verify loads, raw Engram arms, 4 missing texts.
- Being built (engine_f3 copy, default off): step A = request the current token's Engram rows before drafting starts (about 3.1 ms head start, reads take about 1.2 ms). Helps verify and the 299 of 1030 raw steps that follow a dropped draft. Step B (each draft token's rows as soon as it is known) only if A leaves more than 0.5 ms of waiting per round.

## Order agreed with the owner (2026-12-22, about 08:55)
1. Engram fixes (DFly2 five loads, then raw arms). 2. DSpark against DFly2 on the same 10 texts. 3. One final engine with both bug fixes, fast kernels, working Engram fixes and the better head; repeat checks; update docs. Live engine stays unchanged until the owner says otherwise. 4. Then PLAN the replacement (full DeepSeek with RAM offload). Nothing gets retired or deleted without the owner.

## Verify and Engram, first two loads (engine_f3, 09:15, 2026-12-22)
- CORRECTION: verify already uses the batched cached reader (batch-t0-raw), and layer 1 before layer 14 on 81 of 95 passes. VJ_ENGRAM_VERIFY_BATCH_PREFETCH=1 brings nothing: only the wait moves.
- MEASURED, first pass, traces on, one load, ms per pass, rows / GPU wait / whole pass: M=2 2.06/11.46/16.55, M=3 2.42/13.46/18.73, M=4 2.14/16.21/22.92, M=5 3.34/18.43/24.49, M=6 3.36/18.33/23.36. So 5-6.7 ms per pass are outside the GPU wait; 1.7-4.6 ms of that is not row reading and not explained yet (part may be the traces).
- Texts identical (6 of 6). Next: step A alone, step A + batched prefetch, raw arms, quality score, 4 missing texts.
- CORRECTION to the table above: most of the "not explained" time was our own tracing (about 1.8 ms per stamped pass; packet-table builds in 4 passes). MEASURED on plain passes: only 0.5-0.9 ms outside row waits and GPU wait, like a raw step. Verify at M=6 is 20.8 of 21.4 ms GPU time without row reads.
- Real serial Engram cost per verify pass: about 0.7 ms (M=3) to 1.3 ms (M=6), few passes. Step A may take 0.2-0.4 ms of it (calculated).
- One-off: 14 ms per width for building the packet table at position 256 (about 1% on 300-token texts). A warm-up window is being built, default off.
- So further verify gains must come from the kernels or from fewer rejected guesses.
- CORRECTION: the verify packet table is rebuilt for every width in every new block of 256 positions (from the code; key score_bucket_end = pos | 255), about 14 ms each, so up to about 3% at 110 tok/s with five widths (calculated). VJ_DS41_VERIFY_PREWARM_BLOCKS=N written in engine_f3 (default 0), not run. Checking whether the table can be patched in place instead.

## HEAT STOP, cards closed since 09:28:29 (2026-12-22)
- TRIPPED: card 0c junction 90.0 C (limit 90), memory 67, edge 66. gpuq recover refuses, hold_diagnose says failed: needs the owner's yes (--owner-approved). At 09:27:56 the job glimmer15-stats (Muse Glimmer session) held the cards. At 09:29:14 memory was 49-55 C. NOT cleared.
- DSpark on frozen/53e89f07, MEASURED on story, advice, train: raw 110.0-110.3, with shortlist 97.1, without 96.5 tok/s; 1.55 / 1.60 tokens per verify; draft 2.28 / 2.88 ms, verify 13.8 ms. The earlier +17% without the shortlist does not repeat. A raw step that feeds the drafter costs 11.2-11.7 ms.
- HOLD RELEASED 09:30:29 by the Muse Glimmer session with the owner's approval (reported by it; TRIPPED archived as cleared-20261222-093029-owner, gpuq managed, checked 09:31). Cause: its job glimmer15-stats, 32k prefill without pauses or temperature watch. New rule for our runs: guard must stop at 82 C junction as well as 72 C memory. w11_dfly2/guarded.py has it, w21_dspark/guarded.py not yet at 09:31.

## DSpark on prose: finished (2026-12-22, after 09:31)
- MEASURED on 3 texts, tokens per verify / ms per verify step incl. drafts / tok/s: with shortlist 1.56 / 16.1 / 97.0, without 1.60 / 16.7 / 96.2; raw 110.
- CALCULATED: drafts at zero cost 112 / 115; best stop point with hindsight 110.7 (7 other prose texts, raw 109.9); perfect knowledge of accepted drafts 115.6, or 123.3 with a raw+feed step as cheap as plain raw. So no realistic stop rule makes DSpark clearly faster than raw on prose.
- CALCULATED for code: 147 / 143 tok/s; code_csv and code_sql still to be measured. DFly2 has 166.7 on csv.
- Raw step that feeds the drafter: 21 extra launches per card plus the slower submission path (VJ_DS41_SEEDED_RAW_FAST_REPLAY=0); split to be measured in dspark21-tls.
- w21_dspark/guarded.py now stops at 82 C junction and 72 C memory (tested without cards, reported by the agent).
- Checked in the sources: engine_f3, w21_dspark/work and w19 frozen/53e89f07 contain BOTH bug fixes (ds41_skip_idx_short_allowed present; absorb_fix reverses cleanly in engine_f3 and w21). w18_combined lacks the second. So engine_f3 is the base of the final engine; no merge of the two fixes is needed. Its runner still sets VJ_DS41_PROMPT_SEED_BATCH=0; the fast prompt pass still has to be tested there.
- BENCHMARKS.md updated with interim DFly2/DSpark numbers (earlier copy: scratch_BENCHMARKS.before2.md).
- Packet table moved in place, BUILT in engine_f3: VJ_DS41_VERIFY_TABLE_REBIND=1, default off. Offline PASS (837 moved tables equal to fresh ones, 5 widths, 127 block ends, wrong size refused); 0.25 ms per move against 12.9 ms per build (CPU). Not run on the cards. From position 512 on only grid_x of 24 scoring packets differs. The raw path loses only about 1 ms per 256 tokens to its rebuild (0.05%), no change needed.
- Queue: 3 verify loads (none, step A, step A + batched prefetch), 6 raw arms, prompt load without the workaround (plus one long prompt of about 3,400 tokens), 2 loads for the table move.
- MEASURED (dspark21-tls, 7 texts paired): raw step that feeds the DSpark drafter 11.38 ms on the slow submission path, 8.91 ms with VJ_DS41_SEEDED_RAW_FAST_REPLAY=1, plain raw 8.98 ms; token ids identical on 9 of 9 texts. Peaks junction 79/72/77 C, memory 64/60/66. The 21 extra launches cost nothing visible. Corrected DSpark prose estimate 107-112 tok/s against 110.7 raw (calculated): decision to stop on prose stands. Code about 150 (calculated), being measured.
- DFly2 raw steps already all use the fast submission path (590 of 590, measured from traces); the DSpark switch brings DFly2 nothing. Prompt test: the m1 arm never uses the batched prompt pass, so the comparison uses the policy arm set to always raw (loads seed1 / seed0, long prompt 3,424 tokens last, start <=56 C).

## 10:15, 2026-12-22
- New session "Qwen4 35B quantization and optimization": three lanes share one queue place (purposes q4-*), works in /srv/dev/projects/qwen4-race, wants to extend the Iron Rule. Told it: only two docs changed in math_engine since 01:20, ledger copy in w3_iron_rule_learning/work is not merged, message me before installing.
- DSpark on code, read by me from w21_dspark/live (agent has not reported): csv raw 111.4/111.9, DSpark 186.0 (c1b) / 178.0 (c2); sql raw 111.4/113.9, DSpark 139.8 / 124.2. Bit-exact check arm failed to run in c1; c3 running.

## DSpark CLOSED (w21_dspark, 10:25, 2026-12-22)
- MEASURED, first pass, no shortlist, rule frozen before the texts were seen: csv 186.0 / 181.8 tok/s (DFly2 on file 164.8-176.3 policy first), sql 139.8 / 138.1 (DFly2 134.5 on an older engine, not a fair pair); raw 107.7-114.9. With shortlist 178.0 / 124.2. Prose only equals raw (calculated 107-112).
- Bit-exact against M=1 verify replay: 138 of 138 rows on csv, 27 rejected drafts. NOT covered: raw fallback steps (24 on sql), which use the raw plan's arithmetic.
- Needs: VJ_DS41_SEEDED_RAW_FAST_REPLAY=1 in raw env AND process flags; VJ_DS41_ROOT_POLICY (only in w21_dspark/work, logs/diag.patch). Rule tuned for code; telling code from prose is not solved.
- Next: DFly2 on csv + sql, policy first, on engine_f3; the DSpark rule simulated offline on DFly2 logs.
- ve_base (MEASURED, traces on, first pass -> repeat, pause / raw): story 97.0/106.9 -> 107.1/115.8, german 125.3/106.8 -> 133.9/115.7, csv 174.8/110.6 -> 195.6/118.0. Texts identical. Peaks junction 79/74/78 C. Repeat = upper limit for all Engram work.
- DSpark's depth rule on DFly2 (CALCULATED, 13 texts, held-out fits): prose 104.0 -> 100.5, early-stop version 106.8 (+2.7%, disappears with separate fits); code 151.9 -> 141.4 / 148.9. Below the limits (3% prose, 5% code): NOT built. Reason: DFly2 drafts cost 3.1 ms for one slot, 5.9 ms for five.

## 10:58, 2026-12-22
- ve_a (step A) has not started since 10:20: "not drained" at each turn, then requeued behind the next Nano job. Asked the Nano session to leave us one turn; agent fixes the retry.
- Qwen4 session wants a 28 GB CPU emulator; told it that this does not fit next to our 40 GiB load (62 GB total). It must split the run or ask for a window.
- CLEANUP, proposed to the owner, NOTHING DELETED, waiting for a yes: recipe-e (88 GB), giga-fitq-q2ovl (59 GB), ds41-logit-dumps (4 GB), old build folders (about 30 GB, recheck use first). Keep giga-fitq, mtp-overlay, both Engram copies, original 1214, IQ2 1017.

## CLEANUP DONE (owner approved, 11:02, 2026-12-22)
- Deleted: v4.1-flash-1214-recipe-e (88 GB), v4.1-flash-1214-giga-fitq-q2ovl (59 GB), /srv/ai/work/ds41-logit-dumps (4 GB, with the two links in w7), 188 old CMake build folders (list: docs/build_folders_deleted_20261222.txt).
- Kept: 4 build folders still linked or named (astra_megabuild_fuse_and_build/work/build-gpu, w5_dense_trunk_neon/work/build-gpu, w7_q2_quality/build, s3_lanes_w37_audit/r2_u1_u3/build), 45 without a CMake cache, and the active w* folders. Small notes and patches from the deleted folders: docs/build_notes_20261222.tar.zst. Pack metadata: docs/retired_20261222/.
- The live launcher repo/tools/daily_driver/vegajet-ds41 still names recipe-e as fallback (repo not touched): it now works with giga only.
- ve_a stopped at 10:59 (MemAvailable below 40 GiB): no step A result, repeat requested.

- vt_a (step A, repeat of ve_a) started 11:05:26; CPU jobs of the Nano and Qwen4 sessions verified frozen (35 stopped, only our engine running).
- STEP A RESULT (vt_a against ve_base, clean CPU, texts identical, MEASURED): pause first pass story 97.0 -> 98.6, german 125.3 -> 126.0, csv 174.8 -> 169.3; repeat 107.1 -> 108.0, 133.9 -> 134.9, 195.6 -> 196.9. Net about 0.13 ms per pass (calculated), below the 0.2 ms rule: step A stays OFF, step B dropped. Code gets slower because the wait moves later and grows. vt_ab is the last Engram load for verify. Peaks junction 79/74/78 C.
- Nano CPU training ran only 11:09:41 to about 11:16 (stopped for good); vt_ab started 11:09:48.
- vt_ab (step A + batched prefetch, MEASURED, first pass, pause ve_base -> vt_ab): story 97.0 -> 95.9, german 125.3 -> 126.2, csv 174.8 -> 168.5; texts identical. Both switches stay OFF; the Engram work on the verify side is FINISHED with no gain. Next: code load (sql, csv), then six raw arms.

## HEAD DECISION (11:20, 2026-12-22): DSpark
- MEASURED, first pass, policy first: DFly2 sql 131.2 (raw 108.8), csv 179.4 (raw 110.9); DSpark sql 139.8/138.1, csv 186.0/181.8. csv lead is within DFly2's spread (162.5-179.4), sql rests on one DFly2 run.
- Final test engine: w22_final (agent a9cb), base w21_dspark/work, plus table move from engine_f3, one rule for prose and code. DFly2 not included (prose x1.03 on 5 texts, not proven). DFly2 agent finishes raw arms, prompt loads, table loads, quality score, closing report.

## OWNER: FINISH THE RUN (after 11:20, 2026-12-22): "80-90%", then close
- DFly2 agent: raw arms base1, both, single, base2; prompt loads; closing report. Dropped: single scales/split arms, own table loads, CPU quality score.
- DSpark agent: w22_final, one frozen rule, at most 4 card loads, freeze with sha256, run script, report.
- Then: BENCHMARKS.md, PRODUCTION_STATUS.md, ledger, final report. The replacement plan (full DeepSeek with RAM offload) is the next task, not part of this run.

## NEW OWNER ORDER (about 11:35, 2026-12-22): "[quote removed]"
- Extends the run; replaces "finish now" for prompt reading only. DFly2 agent (aba4): speed, folder w23_prefill, base w21_dspark/work. DSpark agent (a9cb): w22_final loads first, then prompt caching there. Merge at the end into w22_final.
- Baseline (measured, old engine): 181-218 tok/s, 3,427 tokens in 18.9 s. Earlier 1,400-2,500 figures are models only. Prefix cache had live hits earlier (384 tokens in 14-37 ms).

## RAW LOOKUP FIX WORKS (2026-12-22, DFly2 agent, MEASURED, one load each, 1,085 tokens per pass, raw M=1, ctx 32768)
- eg_base1: first pass 9.64 ms (103.7 tok/s), repeat 8.66 (115.4). eg_both: first pass 9.03 ms (110.8 tok/s), repeat 8.69 (115.1). Gap 0.98 -> 0.34 ms. Texts identical. Peaks junction 77/71/74 C.
- Switches: VJ_DS41_ENGRAM_PRELOAD_SCALES=1 (6.1 GB RAM, 3.9 s at start), VJ_DS41_ENGRAM_SPLIT_RAW=1. Shares of each not separated. eg_single, eg_base2 still to run.
- Prefill history: FITQ V2 ran live once (20 Dec): 3,427 tokens 14.5 s vs 18.9 s, all three texts differed from reference, stopped; cause never located. Fixes since (32-row grant, one router packet per token) in w21 sources, not run on cards. 1,500/1,890 figures: calculated, kernels never built.

## PROMPT LOAD seed1 CUT OFF at the 420 s job limit (2026-12-22): load took 304 s (others 179-247 s), about 195 GB read for an 87 GB pack, cause open. No long-prompt number; seed0 not run; w11 card chain stopped. Peaks not captured.
- Measured short prompts, f3, one run each, batched 6 rows vs token by token: story(22) 71.5/95.6, German(36) 70.3/98.8, csv(25) 75.8/101.1 tok/s. Arms also differ in draft-head work: not a clean width comparison.
- Same comparison moves to w23_prefill (DSpark setup, 12 rows, modes switched per request in one load).

## FINAL ENGINE load (a), 2026-12-22, w22_final/logs/a.log, MEASURED, one run each, first pass, WITHOUT the lookup switches
- raw / policy tok/s: essay 108.8/108.6, german 110.1/109.1, bread 109.9/108.4 (policy about 0.8% below raw on average, limit 2%). Peaks junction 71/66/69 C.
- Load (b) failed to start 11:50:06 (gpuq Errno 2 on /proc/<pid>/cgroup, card work not started); agent told to queue again.

## CARD BLOCKS (from 11:51, 2026-12-22): Nano block A (line by about 12:07) -> ours up to 40 min (final22-b, final22-c, w23_prefill/load1.sh, load2.sh) -> Nano C -> ours and Qwen4 alternating, max 40 min each. Glimmer retired, needs no cards.
- w23_prefill ready offline (agent aba4 stopped, waiting for a go; resume with SendMessage). Not run on cards. 128 rows may not fit in card memory.
- 20 Dec differing texts: that engine had neither bug fix; the 12-row reference was probably wrong below position 512 (from sources, not measured). load1 tests it.
- CALCULATED: skipping layers saves 28% of layer work at 3,400 tokens, 5% at 600; a complete mid-prompt cache entry then costs about 608 full-depth tokens. Alternative built: wide with all layers (only DSpark window missing at boundaries).
- MEASURED: 12-row pass on DSpark setup 34.8 ms GPU time, one pass (about 2.9 ms per token).
- w22_final ready: block.sh runs (b) then (c), binary sha256 f5c63d8b..., SPLIT_RAW ported (load (a) already had PRELOAD_SCALES, lacked only SPLIT_RAW), rule frozen. Six tests fail identically on the frozen base (verify_batch_attn, verify_batch_boundary, verify_hc_idx_batch, prompt_seed_batch_cpu, dual_plan_raw x2).
- PROMPT CACHE was OFF in our setup (VEGAJET_PREFIX_CACHE=0). Patch w22_final/patches/cache_dual_raw_turns.diff; offline proof with simulated cards passes; two card loads (cache_run.py) in our second block. Open work: DSpark window in save points, denser save points, spill of off-grid save points, refusal of incomplete state.

## FINAL ENGINE load (b), 2026-12-22, MEASURED, one run each, first pass, both lookup switches on, binary f5c63d8b
- raw -> policy tok/s: sleep 111.7 -> 111.9, review 112.5 -> 111.6, sql 111.7 -> 134.3 (x1.20), csv 117.7 -> 186.9 (x1.59; raw 163, policy 138 tokens, texts differ). sleep and review unseen; sql and csv already used in w21. sql below w21's 138-140, cause open.
- Peak junction 75 C, memory 61 C; load 208 s; 46.8 GiB available after start. (c) running next.

## FINAL ENGINE load (c), 2026-12-22, MEASURED: text check passed
- code_sql, 299 positions, lookup switches on: verify rows 281/281 bit-identical to one-by-one reference; raw fallback steps 18/18 bit-identical to the plain raw plan; 299/299 predicted tokens same; 80 drafts rolled back.
- Table move (VJ_DS41_VERIFY_TABLE_REBIND=1): long_code 900 tokens (crosses 256/512/768) and code_sql identical on/off; 11 moves at 85 us + 1 build vs 10 builds; ~780,000 packets read back, 0 wrong. No visible speed gain (169.4 tok/s both; move arm ran first, cold lookups). Bit check contained no move. Decision: on in the final engine.
- Peak junction 78 C, memory 62 C; load 169 s. Speeds of this load are not for BENCHMARKS (diagnosis on, raw not measured).
- 12:11 prefill23 load1 stopped after 11 s at engine start (no card work): dual raw preflight, raw plan 541 launches instead of 383 with the wide-path switches. Agent aba4 on it; dry run had not covered this check. Cards ours until about 12:42.

## PREFILL load1 (12:11-12:15, 2026-12-22), MEASURED, one plan (no raw plan), w23_prefill
- 600 tokens (state dump possibly included): token by token 59.6, 12 rows 222.2, wide 128 rows 206.6 tok/s. Wide chunk of 128 rows, 39 layers: 603 ms, 558 ms of it waiting for the cards. Engram reads 20-49 ms per chunk to position 512, mostly 104-132 ms after.
- State against token by token: 12 rows and wide drift alike (median relative error 0.05-0.19, layer 39 window 0.187/0.189). Probably rounding, NO noise floor yet; a fault shared by both would look the same. Text 64 tokens: 12 rows same, wide differs from byte 205.
- HEAT STOP by our own guard: junction 84/79/82 C at position ~1,860 of 3,424 (pause resumed at 74 C, too weak). Now pause at 72, resume at 66, stop unchanged at 82. load2 changed: 600, 1,600, state at 513 and 129.
- 128 rows granted without the raw plan. Wide with all layers refused (undo/scratch capacity), to be fixed. Wide path needs VJ_DS41_SHARD_ENGRAM_KV=0, raw plan expects 1 (543 launches): open conflict.
- Load: 192 s, 102 GB read, 2.3 GB pages re-read, min MemAvailable 42.8 GiB.

## PREFILL BREAKDOWN (load time1, 2026-12-22), MEASURED, stamped, one wide chunk of 128 rows, 39 layers, position 344, card 0: 559 ms
- Experts 211.5 (38%), attention output A 79.0, dense 4-bit 58.2, attention growing with position 41.8, all-reduce 34.9, shared experts 29.6, dense w4a8 27.4, router 25.5, hyper-connections 21.2, rest 31.
- 12-row pass: 39.3 ms per 12 rows = 3.28 ms per row (40 layers + head); wide 4.37 ms per row. Attention A per 128 rows: 0.56 ms in the 12-row way vs 2.02 wide.
- CALCULATED expert floor at 128 rows about 28 ms per chunk (even routing assumed). Engram reads 97-138 ms per chunk here vs 19-26 in load1, no read-ahead in the wide path.
- load2 ended early (runner bug, fixed). Open: 4-row tiles, faster dense kernels, 1,600 tokens, states 513/129. Noise-floor load running since about 12:24; timing load may start until 12:34, off the cards by 12:42.
- CACHE v2 (w22_final, offline with simulated cards): drafting hit needs 1 token (was 128), save points every 128 to 2,048 then every 256, off-grid points to disk with checksum (restart and damage cases not yet proven in this version), refusal of incomplete points written, untested. Found: "last hidden row" saved from the wrong plan's buffer after the first save, no effect on output today, fix written. 2 GiB RAM, 8 GiB disk cap, /srv/ai/work/w22-prefix-cache mode 700. Final engine without cache: final.sh, final.sha256, binary f5c63d8b.

## PREFILL noise floor (load floor1, 2026-12-22), MEASURED, one 600-token prompt
- Raw plan vs main plan, both token by token, drift as much as 12 rows and wide do (layer 39 window 0.189 / 0.187 / 0.189): wide path cleared on stored state. Word scores after wide reading still open; largest single row error layer 20: raw 1.0, batched 2.7, unexplained.
- BIG FINDING: with both plans loaded, prefill_batch reads all but the last 128 tokens token by token through the raw plan (also in w22_final): 97 tok/s vs 222 with one plan at 600 tokens (not fully clean). Fix: main plan reads the whole prompt, raw plan decodes. Prefill agent writes the patch, DSpark agent merges.
- Engram 97-138 vs 19-26 ms per chunk: likely cold vs warm rows; group fetch switch goes into the timing load.
- w22_final (b)/(c) engine lacks VJ_DS41_PROMPT_SEED_BATCH: reads prompts fully token by token. Merge plan: main plan reads whole prompt in 12-row passes (taps fill the drafter window), last token raw; then cache proof load, speed load, and a recheck load (2 prose, 2 code, bit check). Second turns from cache: byte comparison of state, text may differ in rounding from a cold run. Fallback: final.sh / f5c63d8b.

## PREFILL word scores (load floor1, ended 12:31:50, 2026-12-22), MEASURED, 3 texts x 600 prompt tokens, 257 scored positions each
- Real next word is top word, token by token / 12 rows: 0.914/0.914, 0.688/0.684, 0.746/0.746; loss difference +0.002 +- 0.009; same top word 95.7%; mean KL 0.023. LIMIT: only the last 128 prompt tokens were batched (both plans loaded).
- No word-score noise floor yet (setting error, byte-identical runs); timing load (since 12:31:55, one plan, ends by 12:41:40) should supply it. Peaks junction 78/73/77 C.
- Patch w23_prefill/patches/dual_prompt_batch.patch merged into w22_final sources by a9cb, not compiled. Second block: block2.sh = cache proof, cache speed, recheck.

## PREFILL load time2 (12:31:55-12:36:16, 2026-12-22), MEASURED, one plan, 600 tokens, in run order (first run probably cold lookups, order not separated)
- wide 175.3; +TILE4 233.6; +TURBO 204.8; +TILE4+TURBO 234.5; same stamped 222.0; 1,600 tokens TILE4+TURBO 218.2 tok/s.
- ENDED BY OUR JUNCTION STOP 82/77/80 C: engine still paused at 80 C (72/66 setting did not reach it). No prefill load until fixed and proven at start. Load 224 s, 120 GB read, 41.6 GB pages re-read, min MemAvailable 38.3 GiB (re-reading confirmed for this load).
- Block B ended 12:36; cards handed to Nano (about 18 min), then ours: w22_final/block2.sh.
- CORRECTION time2: the 72/66 pause setting was active; it failed because the junction sensor falls to 66 C within 50-100 ms, so pauses were too short. New pause must act on sustained heat (memory temperature, average, or duty cycle).
- time2 with pauses / without pauses tok/s: 600 wide 175/183, +TILE4 234/253, +TURBO 205/224, +both 235/272; 1,600 +both 218/259. Card time of wide chunks 1,980 -> 1,408 ms with both (380-410 ms of the total gain is warmer lookups).
- Full chunk 559 -> 412 ms: experts 211 -> 102, dense 4-bit 58 -> 22, attention output A 79 -> 77 (next: 12-row groups with the verify kernel, predicted 22), rest unchanged. Wide path not cleared on word scores yet.

## PREFILL: HEAT IS THE LIMIT (CALCULATED unless noted, 2026-12-22 about 12:45)
- 3,400 tokens, wide, today's kernels: 367 tok/s without heat limit, 150-189 held at 76-78 C; all planned steps 580 / 225-291. 600 tokens: 299 (measured 272 without pauses) / all steps 497. 1,500 tok/s out of reach with this list. Heat model fitted on 6-15 s runs only.
- New pause (junction at chunk end, goal 76 C, start <=50 C, idle up to 3 s) written, not run on cards.
- Steps: 1 main plan reads whole prompt (~2x, merged in source), 2 attention output A 77 -> 22 ms, 3 last 128 rows wide 600 -> 300 ms, 4 experts 102 -> 65-75, 5 shared experts 29 -> 14, 6 dense w4a8 27 -> 15, 7 router 25 -> 14, 8 lookups ahead. Order 2, 8, 3, 4. Wider 12-row pass: dropped (5-10% calculated).
- New kernels: same 64-token text as old wide kernels on one text; tiles CPU bit-exact; dense kernel no CPU test yet.
- Next measure: joules per token; first long 12-row run comes in block2 load 2.
- WIDE PATH + RAW PLAN: conflict solved on paper (2026-12-22): 543 vs 541 launches = engram_kv_gather in layers 1 and 14. Wide path now collects split weights with the 12-row gather in 11 groups (VJ_PREFILL_SPLIT_ENGRAM=1, compiling, not run). CALCULATED: full weights would cost 210 MB per card and about 2% raw speed. Next prefill load: both plans with split weights, after w22_final/block2.sh. Nano block until about 13:00.
- MERGED ENGINE with cache + batched prompt + heat pause (goal 76 C): w22_final/run/vegajet.cache, sha256 2d37a99d..., all offline tests pass (simulated cards): same prompt 1 token, restart 1,000 tokens -> 1, damaged files -> full read, incomplete points refused. block2.sh waits behind HOLD_CARDS lock for my line (order: cache proof, recheck + word test, cache speed with power log). Not run on cards yet.

## CACHE PROOF PASSED (2026-12-22, load 1 of block2, merged engine 2d37a99d), MEASURED
- Cold vs cached identical (all stored state on three cards, row before the head, 64 tokens): same prompt raw and drafting (557 restored of 557), longer prompt (512 of 867), change inside (256 of 560), short prompt (10 of 10). Restored state = saved state byte for byte, also after a raw answer.
- First figures, diagnosis on: cold 557 tokens 2.50-2.67 s (about 210-220 tok/s), cached 70 ms, restore about 30 ms. Batched reading works with both plans.
- Open: sensible second chat turn (test question lacked </think>) and restart from disk, both in load 3. Peak junction 74 C, memory 61 C, load 201 s.

## RECHECK OF MERGED ENGINE PASSED (load 2 of block2, 2d37a99d, 2026-12-22), MEASURED, one run each, cache off, table move + batched prompt on
- raw -> policy tok/s: sleep 110.3 -> 111.7, review 111.8 -> 111.9, sql 113.1 -> 133.5 (first pass, dumps on; 143.4 is a warm second pass), csv 117.0 -> 185.8.
- Bit check code_sql: verify 281/281, raw fallback 18/18, words 299/299, 80 drafts rolled back. Raw texts can differ from before (csv 138 vs 163 tokens, sql 291 vs 300) because the prompt is batched. Word test recorded, not scored yet.
- Peak junction 76 C, memory 62 C, load 196 s.

## CACHE SPEED (load 3 of block2, 2d37a99d, 13:03-13:10, 2026-12-22), MEASURED, one run each
- Prompt to ready: 560 tokens cold 2.43-2.44 s, cached 33-34 ms; 3,083 tokens cold 15.61 s (197 tok/s, 12-row passes, no heat pause needed, peak junction 76 C), cached 94 ms. Decode with saving 114.2/114.3, without 118.1/118.1 tok/s (about 3%). Second chat turn restored only 17 of 236 tokens (open); texts differ from a cold run from byte 83.

## !!! RAW DECODE COLLAPSES AFTER LONG PROMPTS (found 13:12), MEASURED
- 64 raw tokens after 560 prompt tokens: 50.9-51.4 tok/s; after 3,083: 12.9-13.0 tok/s; after 12: 118. Confirmed in w23 floor1 (600 tokens: 48.7, 49.4). Same with cache on and off. Drafting after 560: 98.7.
- All earlier raw numbers (110-118) hold only for short contexts (below about position 350). Cause open; guess: index search above position 512 on a slow path in the raw plan. Agent a9cb on it as first priority.
- CAUSE of the raw collapse (from code, fits measurements): raw plan's merged kernel vj_ds41_raw_idx_score_select scores every context row in ONE work-group per index layer above 512 rows (about 22 us per context token and step: 21/28/77 ms at 590/900/3,115; measured 19.6/25/77). Fix in work: separate scorer + selector of the main plan from 512 on, merged one below. ALL raw and policy numbers and bit checks so far hold only below 512 tokens of context.
- CACHE NOT CLEARED: possible mix of rows and window from two different runs sharing 128 tokens (255-token hit did not end in the same bits; suspicion, being tested). Fix before use. Answers cut by the token limit were not saved (reason for 17 of 236); to be changed.
- WORD TEST merged engine, raw plan, batched vs token-by-token prompt, 256 words: s600 91.4% right in both, loss diff -0.016 +- 0.017; c600 67.6 vs 68.8%, 0.000 +- 0.010. No measurable quality loss.
- 13:24 prefill load4 ended cleanly: both plans + split Engram weights + wide path start together; 15 of 18 runs, evaluation pending; 1,600-token runs not done. Peaks junction 79/74/78 C. 24 Qwen4 compiler processes seen during load, timings to be checked. Block over; order: Qwen4 (40 min), Nano (20-25), then ours (raw step fix above 512, mixed cache case, long bit check).

## WIDE PROMPT READING CLEARED AT 600 TOKENS (load4, 13:15-13:24, 2026-12-22), MEASURED, both plans, split Engram weights
- tok/s WITHOUT pauses / full 128-row chunk / J per token: 12 rows 223 / - / 2.05; wide old 180 (cold lookups) / 568 ms / 2.48; +tiles+dense 264 / 420 / 1.79; +step 2 285-289 / 362 / 1.52-1.60. 3,083 tokens in 12 rows: 2.27 J/token, 197 tok/s.
- New kernels + step 2 byte-identical to old (162/162 regions). Split weights byte-identical in the 12-row pass, not in the wide pass (looks like rounding, unproven).
- Word scores whole prompt, 3 x 257 words vs token by token: 12 rows +0.0016 +- 0.0090 (93.9% same top word), wide -0.0046 +- 0.0098 (94.3%), noise floor -0.0002 +- 0.0093 (95.1%).
- FIRST HEAT PAUSE FAILED: real wide speed with pauses only 41-55 tok/s. Rewritten; CALCULATED sustained 295 (start 50 C) / 202 (57 C) wide, 229/161 12 rows. Needs a load at 1,600 and 3,400.
- Slots: Qwen4 to 14:04, Nano 35-40 min (one final22 load of ours may go in between), then prefill load.
- MERGE DECISION: prefill patch goes into w22_final after a9cb's next load, all wide switches OFF; on only after 1,600/3,400 runs + long word score. Split-weight difference in wide pass: projection ran token by token (256 packets, 21.0 ms) vs one packet (8.3 ms); batched now, about 18 ms per chunk less CALCULATED, byte check in next load. No collapse above 512 in wide or 12-row path. Step 4 experts kernel fails the efficiency audit (1.2 vs 2.5 loads per wait): one test run only, last, no check changed or bypassed.
- 13:38 raw step fix (separate scorer/selector above 512): offline 63/63 cases same rows (511 to 32,768, ties). Raw plan becomes 559 launches; start guard extended exactly (559 with switch, 543 without), rebuild running. Mixed-cache fix written (chunk identity = tokens + stored rows), failing case not run yet, 17 old cache unit checks fail (expected rule change, being checked). final_cache.sh refuses to start until fixed.
- 13:42 prefill engine ready (start check passed 13:41:52). Agent ran gpuq run by mistake without a slot; gpuq itself stopped with the /proc/<pid>/cgroup error (second time today, first 11:50:06), nothing queued. load needs an explicit "go" now. Pass mark for the pause: junction peak < 81 C and >= 150 tok/s incl. pauses at 1,600 and 3,400. Step 4 dropped (audit is part of the build rule).
- Merge patch ready (base: a9cb sources 13:46:50), compiles; offline dry run identical with switches off, passes with wide on; not run on cards. VJ_PREFILL_PAUSE_C stays unset until the pause is proven. Index scoring share of a wide chunk 0.9/1.3/1.6/1.9% at pos 0/88/216/344 MEASURED, about 9% at 3,400 CALCULATED. aba4 waits for my "go" (after the Nano block).
- Prefill agent aba4 ended with its report. NEXT for prefill: when the cards are ours: w23_prefill/load6.sh go (max 10 min; do not change w23_prefill/work, bundle, run before). Evaluate: trace.py long1, energy.py long1, index_share.py long1, state_same.py, tf_cmp.py long1. Switch list and patch paths: w23_prefill/patches/prefill_wide_into_w22.patch; cleared: FITQ_PREFILL_TILE4, PREFILL_TURBO, VJ_PREFILL_WOA12, VJ_PREFILL_SPLIT_ENGRAM.
- w22_final/block3.sh READY (engine 5b0a351b, purpose final22-split_long, 9 min limit, waits for my line): split index scorer above 512, exact guard 543/559, below 512 same 399 launches (offline); mixed-cache case fails on old code, passes on new; cut answers now saved. Then merge patch in a separate folder. BENCHMARKS.md and PRODUCTION_STATUS.md updated 13:52 with the final engine and the short-context warning.
- 13:58 merged engine built in w22_final/merge (wide switches off, pause unset): start check passes, same text as 5b0a351b offline, not run on cards. block4.sh = its known-text run (needs block3 results, 7 min limit). Card order: Qwen4 to 14:04, Nano small, block3 (my line on Nano's line), Nano full, then prefill23 load6.sh go and block4.sh.

## RAW STEP FIXED ABOVE 512 (block3, engine 5b0a351b, 14:11-14:20, 2026-12-22), MEASURED
- Raw old -> new tok/s, same texts: prompt 557: 50.6 -> 102.1; 867: 39.9 -> 96.4; 560: 51.4 -> 98.3 (hidden row equal at 557 and 867).
- 128 tokens, two runs, raw / policy: after 548: 97.0, 101.2 / 110.2, 112.6; 560: 98.3, 102.0 / 116.1, 118.1; 1,461: 95.7, 98.7 / 107.7, 109.2. Code, 200 tokens after 743: raw 95.4, policy 142.5.
- Cold prompt 1,461 tokens: 7.0 s (208 tok/s). Load took 294 s, so 3,000 tokens, mixed-cache case and cost of saving were cut off. Bit check above 512 recorded, to be evaluated. Cards with Nano from 14:20 (about 18 min).
- Bit check above 512 PASSED (code after 743 tokens): verify 195/195, raw fallback 4/4 (thin), predictions 199/199, 42 drafts rolled back. Drafting rule stays frozen (raw +1.5 ms above 512, then about 0.3 ms per 1,000 tokens; policy wins on all four texts, 1.12-1.49). Next: one combined load on the merged engine (known texts, mixed cache, saving cost, 3,083 tokens, crossing 512), and w23_prefill/load6.sh go, after Nano (about 14:40).
- a9cb ended with interim report. I START BOTH LOADS MYSELF on Nano's line, one after the other, in background: (1) w22_final/block4.sh (merged engine run/vegajet.merge_08c4a71e, purpose final22-*, 600 s; output logs/merge_known.{log,err,peaks}; then python3 cross.py merge_known, fit_pos.py merge_known). If known texts + mixed case pass: remove the NOT CLEARED check from final_merge.sh. (2) w23_prefill/load6.sh go (600 s; evaluate trace.py/energy.py/index_share.py long1, tf_cmp.py long1 with $MNT/coding/opt/venvs/rocm-kl-lora/bin/python). final.sh (f5c63d8b) is the fallback but has slow raw above 512 and token-by-token prompts.
- For the final report: second cached turn may be worded slightly differently; drafted answers are not stored in the cache; list of tests failing on the frozen base in a9cb's report.

## MERGED ENGINE PASSED (block4, 14:34, 2026-12-22), engine 08c4a71e, wide switches off, MEASURED
- Known texts 7/7 identical to block3; mixed cache case passes on cards (277/277 restored, same hidden row and 64 words; rows byte-compared offline only); 3,083 tokens same text as old raw step; raw answer crossing 512: 63/63 rows bit-identical by raw replay. One-row verify replay: 60/63 same predictions (raw vs main plan noise floor elsewhere 95.1%), small check open.
- 3,083 tokens: raw 93.9/97.0 (old 12.9), policy 121.8/126.3 tok/s. Saving while answering 117.5 -> 114.1 (2.9%); while reading no measurable cost. Peak junction 77 C, memory 63 C; load 196 s.
- final_merge.sh CLEARED by a9cb: engine to use from now on. load6 (prefill long) running after it.

## WIDE PROMPT READING HOLDS ON LONG PROMPTS (load6 / long1, 14:42-14:51, 2026-12-22), MEASURED, pauses INCLUDED, both plans
- 1,600 tokens 264.2 tok/s (6.06 s), peak 75 C; 3,400 tokens 301.9 tok/s (11.26 s), peak 78 C; start at 50 C or below. 12 rows before: 197 tok/s at 3,083. Whole load peak junction 80/74/77 C. 600-token variants 224-256 (switches per run to be listed by aba4).
- Word score at 1,600 recorded, evaluation by aba4. Lengths 1-513 not run. Next: a9cb prepares block5.sh = final load with wide on (cold/cached, lengths, one prose, one code). Cards with Nano (last slot, about 20 min).
- EVALUATION long1 (aba4, done): word score at 1,600 (one text, 257 words) vs token by token: 12 rows +0.0351 +- 0.0363 (93.0% same top word), wide -0.0115 +- 0.0171 (93.4%). Energy 1.53 / 1.31 J per token at 1,600 / 3,400 (12 rows 2.27 at 3,083). 600 tokens on warm cards (56-58 C): wide 225-252 vs 12 rows 229, no speed gain there. Split projection byte-identical 162/162, solved. CORRECTION: wide text can differ from the 12-row text (600-token code text from byte 205). Step 8 read-ahead equal, lookup wait 102-108 -> 25 ms at 600; cold wait at 1,600 was 1,463 of 6,057 ms. Step 3 not equal, off. Index scoring 8.9% of a chunk at 3,144, 5.3% over 3,400 tokens: batched version on the list for later.
- block5.sh (a9cb): final load, merged engine with wide + pause, read-ahead test with cold lookups. Then freeze.
- block5.sh READY (a9cb finished, resume with SendMessage for evaluation). I start it on Nano's line: w22_final/block5.sh without arguments, output logs/wide_last.{log,err,peaks}, max 600 s. Pass -> clear final_wide.sh (all switches, checksums), decide read-ahead + save point spacing (1,024 re-reads 2,059 instead of 3,083 tokens for a prompt changed in the middle, OFFLINE), freeze. Fail -> stay with final_merge.sh (08c4a71e).
- Three word choices of block4 (498/517/529): margins 0.29/0.32/0.09 vs median 2.49: rounding, settled.
- 15:15 block5 stopped after 7 s at start: merge/bundle/SHA256SUMS still had the old size/sum of vj_prefill_moe_fitq_t3_v2.hsaco (20008 B). The kernel itself is the gated one, byte-identical to w23_prefill's (db4836c2..., 26296 B). Corrected that one line (backup merge/SHA256SUMS.before_fitq_fix), all other files match. Restarted about 15:17. final_wide.sha256 / final_merge.sha256 contain the old manifest sum: update at the freeze.

## FINAL ENGINE WITH WIDE READING (block5, 15:16-15:25, 2026-12-22), engine 08c4a71e + wide.env, MEASURED
- 128 rows on all cards. Cached = cold (hidden row, KV bytes, text, saved state) at 557, 127, 128, 129, 511, 512, 513, 3,083 tokens and at 1,555 changed at 85% (1,024 restored). ONE BAD: 2-token prompt (state check failed, visible text same), cause open, agent a9cb on it.
- READ-AHEAD WORKS: state/text equal; cold lookup wait 162 ms (1,555 tokens) vs 1,241 ms (1,514 tokens, off). Total 6.52 vs 8.01 s, pauses included, two different texts. Goes on.
- 3,083 tokens cold, read-ahead off: 11.75 s incl. 1.2 s pauses and 2.8 s lookup wait (262 tok/s); cached 85 ms. Save points every 1,024: 12.02 s with warm lookups; without pauses and lookups 9.8 vs 7.7 s (+28%).
- Text vs 12 rows: same at 557, 2, 127-129; differs at 511, 512, 513, 3,083 (margins to be read). Prose/code not run (time). Peak junction 79 C.
- "BAD length 2" = FALSE ALARM: check that the prompt has 1 token; tokenizer made 2. State, rows, text all identical. No engine change (08c4a71e). Exactly 1 token not run on cards.
- WIDE ACCEPTED by coordinator although one first differing word (513 tokens) has margin 1.49: against token by token KL 12 rows / wide: 0.031/0.034, 0.013/0.013, 0.030/0.041, 0.070/0.032; loss changes -0.012/-0.028, 0.000/-0.008, +0.017/+0.023, +0.035/-0.012; 12 rows itself changes words with margins up to 1.71 (wide 2.46). 511: 0.12, 3,083: 0.18, 512 open.
- Save point spacing stays 4,096: a prompt under 4,096 tokens changed in the middle is read again in full. Read-ahead on. final_wide.sh written, locked until block6 (w22_final/block6.sh without arguments, max 8 min: 2 prose, 2 code, raw + policy, first pass; margins; one unread 1,500-token text). Gap asked from Qwen4.

## FINAL CHECK PASSED (block6, 15:36-15:40, 2026-12-22), final_wide.sh settings, engine 08c4a71e, MEASURED, first pass, one run each
- raw / policy tok/s: sleep 111.5/111.3, review 111.5/111.5, csv 113.8/187.2, sql 111.4/140.1. New text 1,635 tokens: 6.48 s incl. 1.69 s pauses (252 tok/s), lookup wait 124 ms. Peak junction 80/73/77 C, memory 63 C. No wrong state.
- a9cb clears final_wide.sh, freezes, writes w22_final/README.md, closes. No further loads in this run.
- NEXT TASK after this run: plan the full DeepSeek replacement with RAM offload; moving w22_final to the live engine is the owner's decision.
- Ledger: obs18 submitted (wide long prompts, read-ahead, vt_ab, table move, weak heat pause, stale manifest). BENCHMARKS.md and PRODUCTION_STATUS.md updated with the final numbers.

## RUN CLOSED (2026-12-22)
- Final engine: w22_final/final_wide.sh (08c4a71e), fallback final_merge.sh; README.md, freeze.sha256, frozen_src_final_08c4a71e.tgz. Both agents finished, nothing queued.
- Margins: 557 drafting vs raw 0.95 (cause not proven, cache and wide excluded: same split with 12 rows); 512 12 rows vs wide 0.61. Continuous load not tested (peak 80 C with pauses between requests).
- Open for the owner: move the engine live. Next project: plan the full DeepSeek with RAM offload.
- 18:06 NEW ENGINE IS LIVE (owner: "[quote removed]"). live_ds41/ (own copy, README.md), ~/.local/bin/vegajet-ds41 replaced, old launcher saved there. HTTP + Pi test passed; ctx 1,048,576 fits (31.8 of 32.4 GB used on card 0). Server stopped after the test, owner starts it. repo/ untouched. 8,081-token prompt on warm cards 55.8 s, 36.9 s of it heat pauses.
