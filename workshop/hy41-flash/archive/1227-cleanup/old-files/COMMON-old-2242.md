# Hy4.1 Flash on VegaJet: brief for all lanes (last UPDATE counts)
Owner's order, 2026-12-24 evening: Hy4.1 Flash as a VegaJet engine on three MI50. Best quant for the cards, prefill and decode as close to the hardware limit as possible (owner's goal: 90 % of the limit), full 1M context with memory set efficiently, tool calls/MCP and chat server fully working, Iron Rule gate and MRI improved in the same loop and the cards kept in use overnight. The old Hy4 port may be used or thrown away.

## Model and weights
- Weights: /srv/ai/work/hy4.1-flash-iq3_s-xylolabs (Xylolabs IQ3_S; usable once the file VERIFIED exists). Part 1 = network, part 2 = Engram table IQ4_NL (33.2 GiB, stays on the NVMe, read by rows).
- Header copy for CPU work now: scratch copies may vanish, so use `python3 -I tools-hy/hdr.py tools-hy/header-xylo.bin`.
- hy_v4_flash: 42 layers (layer 0 dense, 41 MoE), width 3072, 4 residual streams (iHC). Attention MLA (q_a 1024, kv 512+64 rope), gated output (attn_gate), learnable sink. Sparse layers 0,1,5,9,...,41 (12, 32 heads, index over pools of 4 tokens, 2048 selected positions, theta 1e7); the other 30 use a 512-token window (64 heads, theta 1e4). M-RoPE sections 12/10/10 (new against Hy4: check it; for text all three positions are equal). 512 experts, 16 per token, latent width 1536 (routed_down 3072->1536, experts 1536x1536, routed_up). Engram in layers 1, 11, 21, 31.
- Expert formats by layer (gate and up / down): 1-5 IQ2_XXS / 1-7 IQ3_XXS; 6-15 IQ2_S (up of 15 IQ3_XXS); 16-18 IQ3_XXS; 19-29 IQ3_S; 30-41 IQ4_XS; down 8-18 IQ3_S, 19-41 IQ4_XS. Dense matrices Q8_0, router and HC F32, output matrix BF16.
- Weight by LAYER COUNT before starting: IQ4_XS gate/up 12, down 23; IQ3_S 11 / 11; IQ2_S 10,9 / 0; IQ2_XXS 5 / 0; IQ3_XXS 3,4 / 7.
- Draft: DFly2.1, 5 dense layers, block 8, shares KV and index of layers 25, 29, 33, 37, 41; tensors `model.dfly_layers.*` in shard model-00132-of-00132 of tencent/Hy4.1-flash.

## Ceilings (DERIVED from the file header; bandwidth and copy speeds are measured on this rig)
- One token reads 9.62 GB: dense part 7.08 GiB (mostly Q8_0 attention), experts 1.88 GiB. At 2.52 TB/s: 3.83 ms = 261 tok/s at short context, 4.15 ms = 241 tok/s at 1M if the whole index is scanned. This is one pass without drafts and counts no computing, launching or transfers.
- Prefill: 11.3 G active weights = 22.6 GFLOP per token. FP32 at peak clock on three cards about 1,760 tok/s; packed FP16 twice that, int8 dot products four times, but those change numerics.
- Checked by lane rule from the header (22:10, `gate/math_engine/iron-rule step --model hy41_iq3s_tp3`): 9.61 GB of weights per token, 261 / 241 tok/s hold. Corrections: IQ3_XXS blocks are 98 B (not 104); prefill active weights are 10.9 G per token (the output matrix only for the last one) but attention over the cache adds 1.5 G multiply-adds, so FP32 about 1,620 tok/s at short context and only about 1,040 at 1M, where the index scan adds 6.4 G per token (FP16 twice, int8 four times). The busiest card under core's layout reads more than a third (replicated parts): read floor 4.37 ms short, 4.78 ms at 1M.
- For honesty: DeepSeek IQ1_S reaches 15 ms against a read floor of 2.8 ms today. Report every speed also as a share of these ceilings.
- Memory: 94.5 GiB (31.5 per card). Weights about 67.3 GiB, 1M cache FP16 13.5 GiB + index keys 0.75 GiB if stored ONCE over the three cards, draft about 1 to 1.6 GiB. A cache copied to every card (40 GiB) does NOT fit: stripe it by position or give each sparse layer one owner. No lower cache precision.

## Layout of this project
/srv/dev/projects/hy41-flash/main = branch hy41/main (own clone, base 26c75802 of the DeepSeek engine). Lane = <lane>/src (worktree, branch hy41/<lane>) and <lane>/work (NOTES.md, TRIALS.md, INBOX.md, cards/). Write only in your lane, except INBOX.md of others. Only the coordinator merges into hy41/main. No push, ever. Bulk builds: /srv/dev-bulk/builds/hy41/<lane>.
NEVER write to /srv/dev/projects/ds41-iq1m, /srv/dev-bulk/vj-ds41-swarm, /srv/dev/projects/qwen4-race or /srv/dev-bulk/builds/m5n; reading and copying from them is wanted. Another team works there right now.
New engine files are named core/hy41_*, ops/vj_hy41_*, tools/hy41_*. The interface between lanes is core/hy41_layout.hpp, owned by lane core: propose changes in its INBOX.

## Rules
- Cards only through ./card.sh (gpuq + heat guard, see its head). The DeepSeek team shares the cards: one card when one is enough, at most 120 s per job, no job without a question it answers, several arms in one job. CPU proof first that all addresses stay inside their buffers: one bad read cost everybody a reboot. On a HOLD follow /etc/workstation/GPUQ.md. Never reboot or request one: tell the coordinator.
- Heat stops 82 C junction / 72 C memory stay. Card limit 31.5 GiB.
- RAM: the DeepSeek runs need about 41 GiB free. Compile with -j2 and nice, no process above 6 GiB; mmap for the weights. Disk: stop and report when / or /srv/dev has less than 20 GiB free.
- Iron Rule before code for each speed change (proofs/<slug>/proof.json and PROOF.md), whole-step effect = layers x microseconds. When a card result refutes a forecast, write it down and correct the rule.
- Correctness first: a kernel counts when it matches the CPU reference (float formats exact, relL2 <= 1e-6 where the order of sums differs). No silent fallback. No change of precision or rounding without the owner: price it, write it down, leave it off. Never weaken a test.
- Label numbers MEASURED, DERIVED or ESTIMATE. Failures with their numbers too. Kernel gains under 40 us count only in the whole step.
- No secrets, no personal data in files or requests. Downloads only from the model repositories named here.
- Do not start further subagents. Commit often on your branch as "VegaJet Coordinator" <vegajet@local>. Keep NOTES.md so that a successor can continue without asking.

## Read first
This file, /etc/workstation/GPUQ.md, main/docs/kb/MEASURED_LESSONS.md, main/docs/kb/DEAD_ENDS_SEED.md, /srv/dev-bulk/vj-universal/hy4_spec.md (exact Hy4 step, line by line), and for your part the matching sources: core/ds41_iq1m_* (KFD engine with HC, MLA, sparse attention, 1M index), core/vm_*hy4* (old port, 71.9 ms per token), /srv/dev/projects/qwen4-race/fused/src and /srv/dev/projects/vegajet-m5n (the fast Qwen4 and Nano engines and their chat servers).

## Lanes
core: loader, placement on three cards, flow and exchanges, whole raw step, layout header. | kexp: expert and dense one-row kernels. | attn: window and sparse attention, index, striped 1M cache. | prefill: batched path. | ref: CPU reference, golden values, tokenizer, template, Engram rows. | rule: Iron Rule spec for this model, merge gate, MRI and gap table. | draft: DFly2.1. | dsexp (DeepSeek): small expert formats. | dsserve (DeepSeek): chat server, tool calls, prefix cache.

UPDATE 1 (coordinator). RAM and disk, agreed with the DeepSeek coordinator; replaces the RAM line above.
- All Hy4.1 processes together stay below about 2 GiB. Every compile, test and CPU model run goes through /srv/dev/projects/hy41-flash/heavy.sh COMMAND (one at a time for all lanes, 1.5 GiB limit), with -j1 or -j2. Keep the lock short: build only your own targets. Do not raise the limit yourself; if something cannot work within it, tell the coordinator, who arranges a time window.
- Loader: stream weights to the cards with direct I/O or in small blocks, never hold them in RAM.
- Dumps and build trees only in /srv/dev-bulk/builds/hy41/<lane>. Stop at 20 GiB free on / or /srv/dev.
- Prefer one-card jobs; the DeepSeek runs need all three cards. CPU proof of all addresses before any multi-card buffer or new pointer layout runs.
- Gate constants are fitted to DeepSeek IQ1 kernels: lane rule recalibrates them for our formats. Newer gate versions are announced at the end of ds41-iq1m/COMMON.md.
- Nobody requests a reboot. Tell the coordinator if the cards are stuck.

UPDATE 2 (coordinator). The Engram table (part 2, 33.2 GiB) goes to the SK hynix NVMe, /srv/dev/ai-models/tencent/hy4.1-flash-iq3_s, at the owner's request; the name in /srv/ai/work/hy4.1-flash-iq3_s-xylolabs is a link to it. Open files by that name, follow links, and tune row reads (direct I/O, queue depth) for that drive. Part 1 may move to a slower drive later, it only affects loading.

UPDATE 3 (coordinator). (1) IQ3_XXS blocks are 98 bytes, not 104 (found by lane prefill): weights on the cards 67.27 GiB, read per token 9.61 GB, ceilings unchanged at 261 and 241 tok/s. (2) SAFETY: no prefill run with 64 rows or more on any card, real weights at most 32 rows, until the owner has cleared it personally (30 uncorrectable ECC errors on card 45 during a 64-row run on 2026-12-22).

UPDATE 4 (coordinator). Replaces point (2) of UPDATE 3 for LANE PREFILL ONLY. The owner answered "Yes, step by step" in the coordinator's chat on 2026-12-24 to: batches of 64 rows or more, going up step by step with short runs, starting on the two cards other than card 45, stopping at the first memory error. This means:
- Order 64, 128, 256, 512 rows (then 1024, 2048). One size at a time, one card at a time, on <pci-0c> and <pci-48> first. The next size only after the current one passed on both.
- Each size first as a short synthetic run (a few seconds of load), then real weights. Addresses proven on the CPU before each new size.
- Read the RAS counters (umc, gfx, sdma, mmhub: ue, ce, de) of all three cards before and after every run and write them to CARD-LOG.tsv or NOTES.md.
- Any new ue, ce or de, or a gpuq safety hold: stop, create prefill/work/NO-CARDS, report to the coordinator. No retry.
- Card <pci-45> comes last, and only after the coordinator has seen the results of the other two. This also covers three-card runs.
- All other lanes stay below 64 rows. The Nano and Qwen4 limits are not changed.

UPDATE 5 (coordinator). The owner's order of 2026-12-24 22:19: keep going until 90 % of the hardware limit: 235 tok/s decode at short context, 217 at 1M, about 1,580 tok/s prefill, with exact output. hy41/main now holds ref's tools and core's layout, loader and plain step: rebase or merge from it. The card queue is the bottleneck, so:
- One card job per lane in the queue. Put all variants of a round into that one job (within the time limit) instead of several jobs.
- One-card jobs: spread them over the cards; card <pci-45> is overbooked. Lane prefill keeps its order from UPDATE 4.
- While a job waits: price the next change with the gate, prove addresses on the CPU, write the next kernel.
- Report per round: measured us, bytes, share of the read floor, and the largest remaining gap.

UPDATE 6 (coordinator). THE FAST STEP, owner's order of 2026-12-24 22:22: use the time without weights so that the first real run already does 150 to 200 tok/s, with parts that are proven to work.
- Forecast of lane rule for core's plain step: 11.86 ms = 84 tok/s. Launches 773 = 3.63 ms, exchanges 84 = 1.23 ms, kernels 7.0 ms, against a floor of 3.82 ms (4.37 on the busiest card). 150 tok/s = 6.67 ms, 200 = 5.00 ms, 235 = 4.25 ms. So 4.25 ms is impossible with today's split: balance comes first with launches.
- Four new lanes (Opus), branches from hy41/main: 
  flow: the fast schedule, core/hy41_fast.hpp. At most about 5 launches per layer in the chain (from 18), independent work side by side, exchanges hidden behind work.
  ffn: fused kernels of the MoE half: HC, norm, router, latent down, shared expert, gate/up, down, latent up. Takes inner loops from kexp and dsexp.
  balance: split and placement, so that the busiest card reads at most 1.03 of a third. Paper, price and loader cuts.
  synth: the whole step with synthetic weights ON THE CARDS (random valid blocks made on the card, right sizes and formats): real whole-step speed and trace before the weights exist, and fast against plain step for equality.
- core keeps the plain step as the correctness reference and the engine tool. attn owns the fused attention half (HC pre, norm, q_a, kv_a, q_b, k_b, v_b, attention, gate, out). kexp owns the inner loops.
- Interface changes: announce in core's INBOX, core decides within minutes. Nobody waits: use a local copy meanwhile.
- light.sh COMMAND: second lock for compiles and tests up to 480 MiB; heavy.sh for more.
- "Works" means: equal to the plain step on the CPU emulator (exact, or relL2 <= 1e-6 where the order of sums differs), all addresses proven, then on the card. Forecasts are labelled as such.

UPDATE 7 (coordinator). Lane rule's forecast, corrected: plain step 920 launches, 12.55 ms = 80 tok/s. Even with 5 launches per layer, an even split and hidden exchanges it forecasts 7.0 ms = 143 tok/s. So the kernels themselves must get faster: the Q8_0 matrices are about three quarters of all bytes read. New lane q8 (Opus) owns the one-row Q8_0 inner loop for all shapes; kexp keeps the experts, router and output matrix and hands its Q8 results to q8. attn, ffn and flow take the Q8 loop from q8 as soon as it beats kexp's. MRI tools are in hy41/main.
Build queue: 10 jobs wait at light.sh. Python scripts, greps and tests that run a few seconds in under 200 MiB need no lock. Combine compile and test into one call, build only the kernel you changed, and never hold a lock for a loop or a long search.
