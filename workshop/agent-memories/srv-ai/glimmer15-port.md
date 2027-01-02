---
name: glimmer15-port
description: Muse Glimmer 1.5 30B VegaJet port, RETIRED by the user 2026-12-22 - locations, goal, where it ended
metadata:
  type: project
---

User asked 2026-12-22 for "Muse Ember 1.5" locally; Ember is API-only, so they approved Muse Glimmer 1.5 (INT4) with its DFlash-2 drafter.
Goal: 4 parallel sessions with 250k context at about 200 tok/s each on the 3x MI50, plus fast prefill.

**Why:** it is meant for swarms of 4+ subagents.
**How to apply:** same playbook as [[m5n-port]]; state and next step are in /srv/dev-bulk/builds/glimmer15/HANDOFF.md. `/go` (~/.claude/commands/go.md) means: stay on the path, do the next step.

**Retired 2026-12-22** at the user's word, before the goal was met. Do not resume unless they ask. The user's reason: it cannot swarm properly (4 sessions only 68-70 tok/s each at short context), so it is not feasible. Weights deleted at their request; code and builds kept. Report: docs/models/GLIMMER15_RETIRED.md on branch glimmer15/engine.
