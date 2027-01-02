---
name: ds41-agent-orders
description: "[quote removed]"
metadata:
  node_type: memory
  type: feedback
  originSessionId: <uuid>
  modified: 2026-12-25T23:56:10.483Z
---

For the [[ds41-iq1m-engine]]. Full current order: `/srv/dev/projects/ds41-iq1m/TRACK.md` (2026-12-25).

**PARKED (user, 2026-12-26 20:11): "[quote removed]".** Do not resume unasked. State, speeds and open points: /srv/dev/projects/ds41-iq1m/HANDOFF.md, tag parked-20261226, `main` unreviewed and unchanged.
**Why:** the user found the agents, audits and side tests around the training "way overdoing it".
**How to apply:** if resumed, one small step at a time with few agents.

**Before that (user, 2026-12-26 20:09): "[quote removed]".** Draft training is stopped before the first fit; do not restart it unasked. Recordings are kept.

**Order (user, 2026-12-26 about 20:00):** the 92-slot chat test is parked, the kernel hill climb is paused, the draft training test comes first.
**Why:** drafts gain nothing on hard novel text at 1M, so acceptance is the variable to work on, not sub-millisecond kernels.
**How to apply:** until the first training result, no kernel work. If about 90 to 96 tok/s is reached after training, one push on big parts only: routed FFN, card 0 balance, draft overhead, sparse index.

**Goal (user, 2026-12-26 about 18:10):** "[quote removed]". Read as real prose with drafts at 1M (81.9 tok/s that day). The user does not want to weigh the technical options.
**How to apply:** choose the means myself and report progress against 100. Still ask before a full draft training run, a trained draft as default, or anything that changes what the model writes.

**Orders (user, 2026-12-26 about 11:10), win over everything below:**
- North Star: real-prose DRAFTED speed at 1M, as high as it will cleanly go. The 150 tok/s raw goal is dropped; plain decode stays 100 % lossless.
- Scoreboard and status tables: real prose only, short context and 1M, plain and drafted. No repeated-step speeds. 1M runs log RAM expert fetches per token and wait ms.
- Merge the new decode default into the test version once its audit passes, then clear what blocks 188 expert slots + 8-bit matrices as default.
**Why:** a repeated step showed 78.5 tok/s where real prose gave 55.8, and a wrong baseline made a gain look too big; the user valued that both were caught before calling it a win.
**How to apply:** name baseline and text with every speed; compare a surprising gain with older runs before reporting it.

**Current (user, 2026-12-25 14:00 to 14:40):**
- One track at a time: stability, raw decode, adaptive drafts, 8-bit/CED prefill. Raw stays lossless; about 100-110 tok/s raw accepted instead of 150.
- "Ignore my earlier micromanagement rules and run this the way you think gets the best real-world speed." "No need to ask permission for normal engineering calls." Few workers (at most 3 Opus, disjoint files), all inside the [[irongate-loop-skill]] loop.
- Screen each candidate on one real card before three cards. This replaces [[no-small-gpu-tests]] for this engine.
- Wants speed at full context (64K, 256K, 1M), not only 1,200 tokens.
- Approved: 8-bit prefill behind an off switch with a quality check ([[ds41-prefill8-precise]]); different wording with drafts if the first differing token is a near tie.
- Reports: plain English, one screen, measured speeds, top 3 buckets, yes/no questions. Do not report on other sessions; never pause, drain or kill them.

**Standing limits:**
- No Claude or GPT models through agy (the user called that use "shit").
- `main` stays closed until the user has reviewed `overnight/staging`; lanes never push; no change of numerics without the user.
- "[quote removed]" (2026-12-24): start no large Claude fleet without being asked.

**Why:** effort had been scattered over many lanes (16, then 10) and small tweaks.
