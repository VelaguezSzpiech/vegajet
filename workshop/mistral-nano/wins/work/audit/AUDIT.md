# Audit of m5n/wins (30f5277..ba36c72), 2026-12-22, CPU only
No GPU run was made. "Measured" = in the engineer's logs; "derived" = my calculation; "read" = source/disassembly review.
Scripts: audit/an.py (taps, timings), audit/glue.s (disassembly of the built glue kernels).

## 1. 137.9 tok/s raw on the real model: CONFIRMED as one short measurement; not a general figure
- real.log: 688.795 ms / 95 steps = 7.2505 ms = 137.9 tok/s. Below the owner's floor of 150 (6.67 ms); 8% of the time must go.
- Raw: spec off, k_hist [95,0,0,0], 0 drafted. Token-ahead records packets only; the token id is patched in after it is known.
- Full size: default 40 layers, vocab split 87392+87392+87360 = 262144, top-10 experts. GGUF sha256 verified OK (verify.log).
- Timer: t1..t2 around the step loop. Includes submit, wait, recording, argmax over 3 ranks, printf. Excludes load, a warm-up
  prefill, prefill (156 ms), the first token, detokenisation.
- Corroboration: 40 blocks with mostly zero weights 7.209 ms (128 steps); chunk-1 prefill of the same prompt 7.10 ms/token.
- Sample: 1 prompt, 95 steps, 1 run. 35 of the 96 ids come after </s> (id 2 at index 60): no EOS stop. Speed is unaffected.
- The binary was 5ac2cd5. HEAD (ba36c72, other host memory type) has NOT been timed on the real model. On 6 blocks/3 cards it
  is unchanged (1.331-1.345 ms, 12 prompts x 199 steps, vs 1.335 reported before).
- Sparse attention was not exercised as such: positions 22-116 need one 128-key chunk, and idx_score/idx_select are only
  recorded when pos+1 > 2048 (vj_m5n_engine.cpp:605). This is the cheapest possible context.
- Longer context, DERIVED from per-kernel times in INTERFACES.md:200-201, 8 sparse blocks, rough:
  ~3k tokens: +0.4 ms -> ~7.7 ms, ~130 tok/s. ~32k: +1.2 ms -> ~8.4 ms, ~119 tok/s. Not measured in the engine.

## 2. Output correct: PARTLY
For it:
- Recomputed: 39 taps, worst min-cosine 0.99872 (b05.mixer_out), max relative error 5.1%; router sets identical in all rows;
  first token equals the oracle's (margin 0.107 vs 0.118).
- The oracle was cross-checked against llama.cpp on blocks 0-5 of the synthetic model (commit 8c9a5c8, NOTES), so the reference is
  not purely in-house. I did not re-run that.
- Real answer: "The capital of France is **Paris**." with coherent reasoning. A gross error in any block would normally break this.
Limits:
- Error grows with depth (final 3% after 6 blocks). Nothing measures it at 40 blocks. Cosine 0.998 is a loose gate: a wrong
  epsilon, small scale or bias error passes. The oracle emulates int8 activations, so it shares that approximation.
- NO real-weight numeric comparison exists. engine/work/parity holds only a build; parity_real.sh has never produced ref/ or got/.
  The merge title of 30f5277 ("real-weight parity") names the script, not a result.
- Taps are rank 0 only, 40 prompt positions, M=1, via forward(); not via step()/record_step().
Untested: blocks 6-39 numerically; any real-weight logits/perplexity; any numeric check past position 40; context > 2048 (score/select)
at any size on real weights; sampling (engine is greedy only); MTP on real weights; chunked prefill on real weights and
chunk 64 (its only run ended in ECC errors); post-change multi-row runs have no saved log (spec.sh/tp3.sh print only).
Best next test: teacher-forced logits against llama.cpp on the real GGUF, several prompts, 40 blocks, plus one > 2048 tokens.

## 3. 21% on one card, no numerical bug: CONFIRMED for the timing, no bug found; divergence is explained by rounding (strong, not proven)
- Base mean 3.429, new mean 2.692: -21.5% time (= +27% tok/s). ab.sh prints 4 base and 4 new; only 3 and 2 were reported and the
  output was not saved. Spread is ~1.5%, so the conclusion holds.
- Profile, rank 0: write_mix 29.60->5.39, fmv 31.52->14.93, argmax 142.46->7.26+4.19=11.45. Correct. Three ranks share a card,
  so these are contended times. No base run on three cards exists: the 3-card gain is unknown.
- Token-ahead alone is worth 1% (2.724->2.692); VRAM kernargs 9% (2.948->2.692).
Kernel review (source and disassembly):
- write_mix: E=3 covers 3072; every S element is loaded before its own store and each thread owns its elements, so in-place is safe;
  out never aliases S/u; nreads 0/1/2 leave uniformly, no barrier mismatch; rows use blockIdx.x with correct strides.
  a.dim is ignored (fixed 3072); fine for this model.
- fmv: W stride 768 float4, rows beyond a.rows are zeroed and not written, y stride = rows, float4 aligned. OK.
- argmax: 43 groups <= 64; out-of-range = -inf; NaN/inf -> 3.4e38, which the host rejects; ties pick the lowest index inside a rank
  and the lowest rank across ranks. top/result hold 8 rows. OK.
Divergence at generated index 8 (9th token): base margin 0.018, new 0.016 (margins are between ranks only, so upper bounds). Before it,
margins already differ by ~0.01. An older dump (got40, chunk 8, so not a clean A/B) against got_wins: write_mix outputs differ by
1e-7 in some rows, everything else is bit-equal up to b02, where one row jumps to 1.7e-4 (int8 activation flips), then grows to 1% at
the final hidden. Both are equally far from the oracle (0.0294 vs 0.0298). A 1% hidden change moves logits by about the margin.
Clean proof: dump base and new at the same chunk, and compare teacher-forced logits.

## 4. Token-ahead recording safe: CONFIRMED by reading for the normal paths; error path is weak
- Banks: submit() flips the bank and step() waits before returning, so the bank being written is never in flight. discard() keeps it.
- Ring: ~2 tokens of packets in 8192 slots; reserve() counts recorded packets. Packets are written with valid headers beyond the
  write index, which relies on the CP honouring the doorbell/write index (true in practice, outside the letter of the HSA rules).
- seq: restored to seq_done, which is always set by the step that recorded ahead. Discarded seqs never ran, so flags stay <= seq_done.
  Bank = seq&1 is safe: a rank cannot reach seq+2 before every peer finished seq.
- Prefill drops first; MTP, --dump and --profile never record ahead; context end does not record past 32768 and dies cleanly.
- Measured: multi.log, 4 cycles of 3 prompts x 200 tokens on 3 cards give identical ids each cycle, and r2's first 16 ids equal the
  runs without token-ahead on one card and on three.
- Not tested: context end, discard followed by MTP (cannot happen in one process today).

## 5. Uncached inbox/flags/kernargs protocol: PARTLY (sound design, good empirical support, not proven)
- Kernargs: sfence -> HDP flush register -> mfence -> read back from the same VRAM before the doorbell is the usual sequence. OK.
- Old cached pool: on gfx906 local VRAM without the flag is cached in the L2, which peer BAR writes do not invalidate; the polling
  load's glc/slc bits do not force an L2 miss. So the hazard is real by design. No log shows it failing; it was never run on 3 cards.
- Peer writes to inbox and flag have no HDP flush on the receiver. The protocol relies on data and flag keeping their order through
  the same PCIe/HDP path. 3-card ids equal to one-card ids over many tokens support it; that is evidence, not a guarantee.

## 6. Hang caused by pageable memory, fixed by HSA_USERPTR_FOR_PAGED_MEM=0: UNPROVEN (likely trigger; fix untested)
For it:
- The 00:37:12 hang has a kernel stack: compaction -> try_to_migrate -> amdgpu_hmm_invalidate_hsa -> evict_userptr ->
  evict_process_queues -> hung-queue reset. That proves the mechanism for THAT event, same engine family.
- At 01:10:10 memory was under pressure (51 GB model just read, zscan.py at 33 GB RSS since 01:07); compact_stall 17740 since boot.
- The engine's own 10 s "queue timed out" and "all-reduce timed out" messages are absent, so preemption started close to the hang.
Against / gaps:
- 01:10:10 has no stack trace. The cause is inferred from the earlier event.
- "Reclaim" is not it: swap use is 0. Page migration by compaction is.
- Root enabler not mentioned: this boot has amdgpu.cwsr_enable=0. Without wave save/restore, spinning waves can only drain. ANY
  preemption (another process on the card, VRAM/GTT eviction) can hang the engine; the fix removes one trigger.
- Unexplained: the all-reduce gives up after 2 s and preemption waits 9 s, so one all-reduce should have drained. Possible reason: the
  timeout is not sticky, so later all-reduces each wait 2 s more (defect 1). Or the waves were hung for another reason.
Alternatives: card 45 itself (30 uncorrectable ECC errors at 00:45:36; a third preemption failure at 23:35:01, process unknown; at
01:10 only this card of three failed); an engine all-reduce stall found by an unrelated preemption; lost PCIe peer write.
Earlier runs used only card 45, so its history is partly selection.
- The run after the fix (multi.log, ~3 s of decode, 6 blocks) had no memory pressure applied and proves nothing about the hang.
Settling test: trace amdgpu_amdkfd_evict_userptr (ftrace), loop /proc/sys/vm/compact_memory plus a large file read, and run the old and
the new setting for 10+ minutes each on 3 cards, then again with card 45 in another rank. Old hangs with evict events and new does not
= proven. New also hangs = engine or card.

## Defects
1. MEDIUM vj_m5n_glue.hip:154-161 (pre-existing): the all-reduce timeout is not sticky. One lost flag: ranks 0 and 2 leave with x
   unsummed, run on with wrong data, and wait 2 s in each following all-reduce (73 per token = up to 146 s). The host dies at 10 s
   (m5n_hsa.hpp:305) and exit()s with waves still spinning; with cwsr_enable=0 that risks "Queue preemption failed" and a card reset.
   Fix: check a.status (or a local abort flag) first and skip waiting once set; drain before exit.
2. MEDIUM m5n_hsa.hpp:43-46: the comment and COMMON.md UPDATE 10 present the fix as complete. It does not cover other preemption sources.
   Failing scenario: a second KFD process starts on a card in use during decode.
3. LOW vj_m5n_engine.cpp:1093: no EOS stop; text after </s> is generated and counted.
4. LOW vj_m5n_engine.cpp:318 vs :757: logits hold 4 rows but the guard allows 8. Not reachable today (depth is capped at 3).
5. LOW process: ab.sh, tp3.sh and spec.sh results were not saved, so they cannot be re-audited.
No defect was found in the new kernels.
