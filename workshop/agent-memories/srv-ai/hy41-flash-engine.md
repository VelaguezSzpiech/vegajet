---
name: hy41-flash-engine
description: Hy4.1 Flash VegaJet engine started 2026-12-24 - user's goals, chosen quant, project path, lanes
metadata:
  type: project
---
User order 2026-12-24 evening: best Hy4.1 Flash quant for the three MI50 cards, own VegaJet engine, optimized overnight with DeepSeek, Opus and Sonnet subagents, Iron Rule and MRI improved in the same loop, full 1M context, tool calls/MCP working, goal 90 % of the hardware limit for prefill and decode. The old Hy4 port may be thrown away.
**Chosen:** Xylolabs IQ3_S, because it leaves room for one FP16 copy of the 1M cache. IQ4_XS (81 GiB) does not fit beside it.
**How to apply:** the brief with rules, ceilings and lanes is /srv/dev/projects/hy41-flash/COMMON.md. Claude lanes are subagents of the session that started them, DeepSeek lanes run as user services hy41-lane-*. The DeepSeek IQ1_S team shares the cards ([[ds41-iq1m-engine]]). Storage wishes: [[models-to-keep]].
2026-12-24 22:19, user: "[quote removed]" (235 tok/s decode, 217 at 1M, about 1,580 prefill). Continue without asking; prefill batches of 64+ rows cleared step by step for lane prefill only (COMMON.md UPDATE 4).
2026-12-24 23:19, user: "[quote removed]". Keep only a few Claude agents (then: core, synth, attn, ffn), use the DeepSeek lanes (dsexp, dsserve) for the rest, start no new Claude agents without asking.
Goal set by the user 2026-12-24 23:02: about 250 tok/s raw decode, more with drafts, at least 1,500 prefill.

Owner, 2026-12-24 23:58: aim for 250 tok/s raw decode, at least 230; do not lower the target.

**PARKED again 2026-12-26 about 23:40** after a 2-hour sprint the user ordered; do not resume unasked. No speed goal was reached. New and verified: `current/merged`, one program for fast prompt reading plus drafts (up to 2048 tokens). Closed: 4-bit dense weights and top-k experts (quality), 8-bit prefill math, 8 draft rows. Prompts past 2048 run but are not verified.
**How to apply:** start with /srv/dev/projects/hy41-flash/HANDOFF.md (sprint section on top). Numbers live there.
