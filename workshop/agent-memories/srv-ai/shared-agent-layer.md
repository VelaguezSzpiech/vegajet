---
name: shared-agent-layer
description: "Where the one shared rules file and skill set for Claude, Codex, agy and pi live (consolidated 2026-12-26)"
metadata:
  node_type: memory
  type: reference
  originSessionId: <uuid>
  modified: 2026-12-25T23:57:10.390Z
---

Shared rules: `$HOME/.agents/AGENTS.md`. Codex, pi, Gemini and both agy profiles (`~/.agui/agui1|agui2`, isolated HOME) link to it; `~/.claude/CLAUDE.md` imports it. Shared skills: `$HOME/.agents/skills` (Claude links each one). VegaJet entry skill: `vegajet`. Originals from before: `~/.agents/backup-20261226-consolidation/`; report: `/srv/ai/vegajet-agent-audit-2026-12-26.md`.

**How to apply:** edit rules and skills there, never in a per-agent copy.
