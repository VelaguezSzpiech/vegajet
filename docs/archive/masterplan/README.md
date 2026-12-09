# VegaJet Masterplan Pack — 2026-11-30

The audit of the "Milky Way Masterplan", plus Roadmap v2 with your additions (AutoPack, AutoCut, more AMD cards, model advisor, UI, Windows, docking SDK).

| File | What it is |
|---|---|
| `01_EXECUTIVE_SUMMARY.md` | One-page summary of the plan, the audit and the new roadmap |
| `02_AUDIT.md` | Full audit: verified math, errors, unverified claims, gaps, your asks rated |
| `03_ROADMAP_v3_SPRINT.md` | **Active plan v3.1:** critical-path sprint, v0.2.0 Dec 11, v1.0-rc Dec 21; 12 efficiency rules; rig budget |
| `04_HARNESS_RUNBOOK.md` | **How to run it:** one conductor + 6 parallel worker sessions pulling from a git task board; setup, prompts, launch, recovery |
| `orchestration/CONDUCTOR_PROMPT.md` · `WORKER_PROMPT.md` | The two prompts, standalone, for headless loops |
| `03_ROADMAP_v2.md` | Earlier human-paced plan, kept for reference |
| `orchestration/ORCHESTRATION_PLAYBOOK.md` | Agent roles, parallel lanes, cross-vendor review, merge trains, rig scheduling, daily cadence |
| `orchestration/AGENTS.md` | Drop-in repo rules every agent loads (gates, rig rules, never-do list, PR template) |
| `orchestration/briefs/` | 10 paste-ready lane briefs (A0–A2, B1–B9) |
| `backlog/ISSUES_v3_SPRINT.csv` | 54 tasks with priority, capabilities, dependencies, effort, rig need, day, acceptance (board seed) |
| `tools/board.py` | Git-backed task board: atomic claims, leases, review/done, hardware gating (race-tested with 6 agents) |
| `tools/worker_loop.sh` | Restart loop for headless worker sessions |
| `tools/rig_queue.sh` | flock-based GPU job queue: per-card locks, whole-rig jobs, priorities, JSON results |
| `specs/AUTOPACK.md` | Automatic quant packaging for any card mix (`.vjpack`) |
| `specs/AUTOCUT.md` | Automatic expert pruning + RAM offload with 90% speed / 98% quality targets |
| `specs/HARDWARE_SUPPORT.md` | Tiers: gfx906 family, MI100 (gfx908), MI25/Vega (gfx900), what's out of scope |
| `specs/MODEL_ADVISOR.md` | "What should I run?" — planner + signed daily catalog |
| `specs/UI_AND_WINDOWS.md` | Web UI panels; the honest three-path Windows plan |
| `specs/DOCKING_SDK.md` | Network API, C ABI, plugins, and the AGPL licensing decision |
| `specs/catalog.example.json` | Catalog entry schema |
| `backlog/ISSUES.csv` | 38 issues with dates, dependencies and acceptance criteria (import into GitHub/Linear) |
| `backlog/WEEK1_CHECKLIST.md` | Day-by-day plan for Dec 1–7 |
| `tools/vegajet_plan.py` | **Working prototype** of the AutoPack/AutoCut planner and `vegajet fit` (Python, no deps) |
| `tools/sample_output.txt` | Planner output for 8 rig/model scenarios |
| `vegajet-roadmap.html` | The interactive roadmap page (also published as an artifact) |
| `slides/project/` | Source of the 12-slide deck (also published as an artifact) |

Try it:
```bash
python3 tools/vegajet_plan.py fit  --gpus mi50-32:3 --ram-bw 40
python3 tools/vegajet_plan.py plan --model qwen3-235b-a22b --gpus mi50-32:4 --ram-gb 128 --ram-bw 40
```

Bottleneck note: with five AI plans, code is no longer the limit. Rig hours, hardware you don't own yet, and your review time are. See the playbook.
