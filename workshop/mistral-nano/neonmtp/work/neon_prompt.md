GOAL: make decode WITH THE BUILT-IN MTP HEAD (depth 3, blk.40) of Mistral 5 Nano (NemoChonk-Nano 95B) on this machine's 3x AMD MI50 at least 2x as fast as raw decode on ordinary PROSE, implemented end to end, correct, on the real weights. Raw is 204 tokens/s today on real weights (branch m5n/wins), so 2x means about 400 tokens/s. Give both the ratio and the absolute speed, against the raw build of the same day. You own this goal and choose how to get there. Keep working until it is achieved or you can show with math and measurements why it cannot be.

Your code: /srv/dev-bulk/builds/m5n/neonmtp/src (git worktree, branch m5n/neon-mtp, based on m5n/wins). Scratch: /srv/dev-bulk/builds/m5n/neonmtp/work.

Where it stands (2026-12-22 02:55, measured on the real weights, 3 cards)
- `--spec mtp` is correct (same text as raw on every prompt) but NOT faster: 0.8-1.09x raw.
- Acceptance with the full 262144-token draft head, k=3, prose: depth 1 0.55-0.73, depth 2 0.42-0.62, depth 3 0.29-0.62; 1.9-2.5 tokens per step. The 32k shortlist loses about 0.1 at depth 1.
- Trunk step by rows M=1/2/3/4: 4.72/6.83/8.42/9.99 ms (v26). v28 (merged in m5n/wins: vj_wave_reduce.hiph, one-round-trip row sums) cuts M=4 by about 14% on 6 blocks. Three drafts add about 2.4 ms.
- So with free drafts the v26 bound is only 1.23-1.40x raw; 2x at k=3 needs verify + drafts in about 5.1-6.6 ms. Both sides must improve a lot: more tokens per step AND a much cheaper step. Your previous run's data is in work/run1_real.log (it stopped at a GPU hold that the owner has since released).
- First commands: merge m5n/wins (84f4014 or later) and rebuild. It includes cool_down() between requests; keep it.
- The coordinator works on the same goal in m5n/wins at the same time. Work independently, commit each measured win on its own so the two can be merged, and write a short table (change, before, after, measured or forecast) in work/NOTES.md.
Speedup = accepted tokens per step divided by (verify step + draft time), relative to one raw step.
Output must stay lossless: greedy ids identical to raw decode up to documented rounding ties. Do not raise acceptance by loosening the check, and do not tune on the prompts you report.
Ideas to rank, not orders: cheaper verify of M = 2-4 rows (one launch per stage, shared expert loads), a cheap draft step (32k draft shortlist on the LM head exists), adaptive depth from draft confidence, overlapping draft and verify, no host round trips between them, n-gram drafts when MTP confidence is low.

Read first, in this order: /srv/dev-bulk/builds/m5n/LEARNINGS.md (past wins and dead ends mapped to this model), COMMON.md (all UPDATEs; 9-11 matter for safety), INTERFACES.md, wins/work/audit/AUDIT.md, mtp-prefill/work/NOTES.md, and neon220/work/NOTES.md (the raw-decode lane, with coordinator notes). Then, read-only: /srv/dev-bulk/vj-ds41-swarm/PROVEN_MOVES_AND_DEAD_ENDS.md, HANDOFF*.md, its math_engine/catalogs, ~/.agents/skills (vegajet-iron-rule, vegajet-bar0-tp3, vegajet-offline-gate, gfx906-mi50-isa). Another live session owns vj-ds41-swarm: never edit it.

Model (installed and checksum-verified): /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/. Q8_0 trunk, native MXFP4 experts. No lossy re-quantization. Tokenizer: tools/m5n/m5n_tok.py. 6-block synthetic model for fast tests: mtp-prefill/work/synth6m.gguf. Real-weight CPU reference of all 40 blocks (int8 emulation, prompt "What is the capital of France?"): wins/work/par40/ref, compare with tools/m5n/m5n_oracle.py cmp.

Measured facts to use
- Kernels of one stage in separate AQL packets run one after another, at least ~4 us each, whatever the barrier bit or fences say. Put siblings in one launch (ops/kernels/m5n/vj_m5n_set.hip). `--profile` prints per-stage times ("path rank" lines).
- HBM about 840 GB/s per card; replicated weights cost full bytes on every card.

Lanes: raw M=1 decode belongs to neon220 (branch m5n/neon-raw) and to the coordinator (branch m5n/wins). Do not redo raw work; merge m5n/wins when it improves. Your own code is only your worktree and work folder. Commit often there; never push.

Method (Iron Rule, math first)
Copy /srv/dev-bulk/vj-ds41-swarm/math_engine to your work/math_engine (its sealed model nemochonk_nano_tp3 has the exact verified weights) and work only in the copy. Lift and rank the real bottlenecks from your own measured profile, write a proposal, prove it, implement only what is proved, pass the compiled-code gates, check parity, measure, record wins and failures, repeat. Seal your own measured baseline in your copy; never edit sealed specs or gates to make something pass. Before calling anything achieved, have an auditor that did not write the code check it (env HOME=$HOME $HOME/.local/bin/pi -p --no-session --provider openai-codex --model gpt-6.3-astra --thinking high "<task>"), fix its findings and re-audit.

Hardware rules (not optional)
- Three-card GPU jobs only through /srv/dev-bulk/builds/m5n/gq3.sh PURPOSE MAXSEC CMD (COMMON.md UPDATE 14). Test on one card or on the CPU first, batch your measurements, keep each job under 2 minutes (one real-model load may take up to 5).
- Keep the pinned host-memory guard (HSA_USERPTR_FOR_PAGED_MEM=0 and require_pinned) and the latched all-reduce timeout. No large file reads or copies while GPU jobs run.
- Never run prefill chunk 64 or wider, or the 64x64 GEMM kernel, on any card: that test ended in 30 uncorrectable memory errors on card 45 and has not been cleared by the owner. If your math needs it, say so in STATUS as a question; keep going with what is allowed.
- Any new uncorrectable error, hold or hang: stop GPU work and report. Never clear holds, reset devices, change clocks or power, reboot, or use permission-bypass flags. No model downloads. Builds -j4 at most.

Honesty
Achieved means: measured on the three cards with the real weights, correct output, audit passed. A proof, forecast or synthetic run is not that; say which you have, with prompt, token count and number of repeats. Keep work/NOTES.md current so a fresh run can resume.

End of every run: write work/STATUS as one line starting with ACHIEVED, IMPOSSIBLE (proof in work/REPORT.md), BLOCKED (what you need from the owner), or CONTINUE (next step).
