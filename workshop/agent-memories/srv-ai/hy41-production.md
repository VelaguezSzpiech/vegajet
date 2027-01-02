---
name: hy41-production
description: Hy4.1 Flash daily server `vegajet-hy41`, one engine for short and 1M context, promoted 2026-12-27; where it lives, what not to redo
metadata:
  type: project
---
Owner's order of 2026-12-27: clean up Hy4.1 and unify everything into ONE daily engine (uncensored by default, 1M context, drafts everywhere). Result: command `vegajet-hy41` (`--stock` for the original weights), installed in /srv/dev/opt/vegajet-hy41/current, chat page on port 8100.
**Why:** the owner wants one simple launcher for every day, not test scripts; this replaces the PARKED state in [[hy41-flash-engine]] and [[hy41-agent-orders]].
**How to apply:** speeds, limits and open ideas are at the top of /srv/dev/projects/hy41-flash/HANDOFF.md. `current/merged` and `current/unbound` are the fallback, keep them until the owner says otherwise. No further speed work unasked.
Lesson: a heat brake must act on the recent peak, not on one reading; the chip falls 12 C within 0.1 s of a break.
