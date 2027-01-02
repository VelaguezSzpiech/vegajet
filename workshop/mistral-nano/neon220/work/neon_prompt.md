GOAL: make Mistral 5 Nano (NemoChonk-Nano 95B) decode RAW M=1 at 220 tokens per second or more on this machine's 3x AMD MI50, implemented end to end, correct, and running on the real GPUs. You own this goal and choose how to get there. Keep working until it is achieved, or until you can show with math and measurements why it cannot be.

Where things are
- Your code: /srv/dev-bulk/builds/m5n/neon220/src (git worktree, branch m5n/neon-raw, based on the engine that already does greedy decode). Scratch and notes: /srv/dev-bulk/builds/m5n/neon220/work. Commit often.
- Read first: /srv/dev-bulk/builds/m5n/COMMON.md (all updates), INTERFACES.md, neon/work/FORECAST.md, and the engine and gdp NOTES.md under the same m5n folder. Other agents keep committing on m5n/engine, m5n/gdp, m5n/moe-attn, m5n/mtp-prefill: merge what helps.
- Model: /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/ (if absent, /srv/ai/work/mistral5-nano-gguf/). Q8_0 trunk, native MXFP4 experts. No lossy re-quantization that costs output quality.
- Past weeks of learnings, use them and do not repeat dead ends: /srv/dev-bulk/vj-ds41-swarm/PROVEN_MOVES_AND_DEAD_ENDS.md and HANDOFF*.md, its math_engine/catalogs and math_engine/docs, ~/.claude/projects/-srv-dev-bulk-vj-ds41-swarm/memory/, ~/.agents/skills (vegajet-iron-rule, vegajet-bar0-tp3, vegajet-offline-gate, vegajet-mri-swarm-loop, gfx906-mi50-isa, agent-audit-loop), and docs/kb in your source tree. All of that is read-only: another live session owns vj-ds41-swarm.

Method (Iron Rule, math first)
Lift and rank the real bottlenecks, write a proposal, prove it, implement only what is proved, pass the compiled-code gate, check parity, measure, record the result (including failures) in the ledger of your private math_engine copy (start from neon/work/math_engine), repeat. The Iron Rule needs a measured NemoChonk baseline before it can prove a speedup: get one and seal it in your copy. Before calling anything done, have an independent auditor that did not write the code check it (Astra: env HOME=$HOME $HOME/.local/bin/pi -p --no-session --provider openai-codex --model gpt-6.3-astra --thinking high "<task>"), fix its findings and re-audit until it passes.

Real hardware rules (these protect the machine and another running job, they are not optional)
Three-card jobs only through /srv/dev-bulk/builds/m5n/gq3.sh (COMMON.md UPDATE 14). GPU work only through /usr/local/bin/gpuq as COMMON.md and /etc/workstation/GPUQ.md say, short jobs. Card 0 may be busy (check gpuq status; the queue decides). Card <pci-48> trips the safety stop under 15-20 s of sustained load until a reboot: short bursts only. Never clear holds, reset devices, or change clocks or power settings. Do not use permission-bypass flags. No downloads of models. Builds -j4 at most. A reboot may happen: keep work/NOTES.md current so a fresh run can resume.

Honesty
"Achieved" means measured on the three cards with the real weights, correct output, and audit passed. A proof or forecast without that is not achieved; say which you have. Never edit sealed specs or gates to make something pass, other than sealing your own measured baseline.

End of every run: write work/STATUS as one line starting with ACHIEVED, IMPOSSIBLE (with the proof in work/REPORT.md), BLOCKED (what you need from the owner), or CONTINUE (next step).

Note on dead neurons: some experts have neurons whose w2 (ffn_down) column is exactly zero (mostly blk 3-14; full counts in
/srv/dev-bulk/builds/m5n/scan/neurons.json). Skipping them is mathematically exact, but a sample suggests only about 1-2% of
expert weights, so do not spend time on it unless your ranking says it matters.

The model may still be downloading (/srv/dev-bulk/builds/m5n/scan/after.log says "installed" when done; never use a partial file).
Do not wait for it: the architecture and real tensor table are known. The shared Iron Rule
(/srv/dev-bulk/vj-ds41-swarm/math_engine, read-only for you) now has the sealed model and plan nemochonk_nano_tp3 next to DeepSeek.
It has no NemoChonk baseline yet.

Read /srv/dev-bulk/builds/m5n/LEARNINGS.md before anything else: measured wins and losses of past weeks mapped to this model, and which parts the coordinator already does on branch m5n/wins (merge it, do not redo it).
