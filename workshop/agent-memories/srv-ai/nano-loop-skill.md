---
name: nano-loop-skill
description: Skill nano-loop (free local Nano Turbo workers in checked loops) built 2026-12-28 for all harnesses, not yet run with the real model
metadata:
  type: project
---
Skill `nano-loop` in `$HOME/.agents/skills/nano-loop`, command `nano-loop` (free-form loops from `loop.json`, plus shortcuts improve, map, find). Linked for every installed harness except CodeAF, which has no skill folder.

**Why:** the user wants to use the free local Turbo agents in ten-lane loops for any task; good but not frontier models, so every answer is checked.
The user rejected a version with only three fixed modes (2026-12-28): loops must be general and built per request.
**How to apply:** offer it for bulk or repeatable local work. Start the server (`--serve`, all three cards) only when the user asks for a run. Installed links follow [[shared-agent-layer]].
