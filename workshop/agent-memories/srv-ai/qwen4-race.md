---
name: qwen4-race
description: Qwen4-35B-A3B engine race (Claude, Astra, Neon lanes) - location, chosen weights, and the owner's storage exception
metadata:
  type: project
---

Started 2026-12-22. Three lanes each build a new Qwen4-35B-A3B engine for the 3 MI50s; the old Qwen engine is to be removed, not reused (owner's order). Goal: highest decode and prefill, raw and MTP, single and above all multi-stream, plus a Qwen4 entry with real-weight simulation in the Iron Rule.

- Brief for all lanes: `/srv/dev/projects/qwen4-race/COMMON.md`.
- Weights: Unsloth UD-Q4_K_XL, revision 3260a77d, with the Q8_0 n-gram table.
- **Storage exception (owner, 2026-12-22):** this model lives on the SK hynix NVMe, `/srv/dev/ai-models/qwen/`, linked from `/srv/ai/models/qwen/`.

- Goals set by the owner: 280 tok/s raw and 500 with MTP for one chat over all three cards, good prefill and prefix cache; multi-stream must be faster in total.
- Merged version: branch `qwen4/fused` in `/srv/dev/projects/qwen4-race/fused/src` (local commits only, never pushed). Results and orders are the UPDATE sections of COMMON.md; the last one counts.
- Long GPU jobs show falling prefill because the heat guard pauses above 82 C: measure prefill in short jobs.
- An empty launch costs 1.27 us (measured), so kernel time is the limit, not the launch count.

**Why:** the owner wants free space kept on the main drive, and the INTENSO NVMe had only 37 GB free.
**How to apply:** the exception covers this model only; other models still follow STORAGE.md. Related: [[m5n-port]].
- Status 2026-12-23 09:30 (exact, build65m): raw 212 tok/s, stuck (all of Astra's raw ideas measured, no gain); MTP on seven short texts 310, 1100 tokens 368, code rewriting about 595; prefill 1211 (512 tokens) and 1119 (2048). 24 chats 1029 over three cards, 1271 with one engine per card. Chat server vj_q4_serve (greedy): several chats with drafts, tool calls, prefix cache, all tested on the cards.
- FINISHED 2026-12-23: the owner said to keep the results, stop optimising, document and make it usable like DeepSeek and Nano. Live: `vegajet-qwen4` (port 8090, Pi provider vegajet-qwen4), installed in /srv/dev/opt/vegajet-qwen4/current, guide README.md there; source docs/models/QWEN4.md on branch qwen4/fused.
**How to apply:** no new speed work or Astra/Neon orders for Qwen4 unless asked.
