---
name: m5n-port
description: Mistral 5 Nano (NemoChonk 95B) VegaJet port started 2026-12-21 - locations and goals
metadata:
  node_type: memory
  type: project
  originSessionId: <uuid>
  modified: 2026-12-21T22:49:44.533Z
---

User asked 2026-12-21 to install and optimize Mistral 5 Nano on the 3x MI50 rig with 5 Sonnet agents, the Iron Rule and the VegaJet MRI telemetry. Goals: raw decode 200-300 tok/s, more with MTP, prefill about 1500 tok/s.

- Official weights (revision 001e8a39): deleted 2026-12-22 (partial download); source URLs are beside the model
- Engine clone: /srv/dev/projects/vegajet-m5n, lane worktrees under /srv/dev-bulk/builds/m5n/
- Plan: ~/.agui/agui2$HOME/antigravity-cli/brain/<uuid>/plan_3_mistral5_nano_1day_maxout.md (its staging paths are stale)
- Another session (DeepSeek optimization) shares the GPUs; use gpuq only.

Measured 2026-12-22 on the real weights (single chat): raw 207 tok/s, MTP about 258 on prose (1.25x, same ids), prefill about 1,070-1,120.
The user then asked for four chats at 200 tok/s each: branch m5n/batch, `--lanes`. Details and later numbers: /srv/dev-bulk/builds/m5n/COMMON.md.
**Why:** the goal is maximum speed with identical output. **How to apply:** read the last UPDATE in COMMON.md first; GPU runs need the heat guard (card 0 reached 90 C on 2026-12-22).

User decision 2026-12-22: no retraining of the MTP draft head; go for the best numbers without it.
**Why:** estimated gain 0-3 %, a trial on 8 texts changed nothing. **How to apply:** do not propose or start draft-head training again; work on step cost instead.

State 2026-12-22 16:00: finished. Final build: branch m5n/release f2bb092, build release/work/r7 (gates pass without waivers; MTP 1.27x, best estimates 1.5-1.6x with this head); start with /srv/dev-bulk/builds/m5n/nano serve | chat | ask. Final numbers and open points: /srv/dev-bulk/builds/m5n/HANDOFF.md (raw 214, MTP 271.5 on prose, four chats 548 total, prefill about 1,100, prompt cache byte-exact). MTP 2x not reached; strict 48-register gate not passed.
User asked for prefill and prompt caching as the last step, then "[quote removed]". **How to apply:** no new speed projects for Nano unless asked.
