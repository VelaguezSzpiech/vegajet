# Orchestration Playbook — running VegaJet with an AI fleet

## The fleet and what each is for
| Plan | Role | Lanes it owns | Why |
|---|---|---|---|
| **Claude 5x** (Claude Code) | **Architect + integrator + runtime/kernel lead + rig operator** | Contracts, KFD runtime, transports, AutoCut CPU path, final integration, merge-train captain | Strongest at long agentic sessions on systems code. Runs on the rig machine, so it owns the `/dev/kfd` queue |
| **Codex 5x** | **Heavy implementer** | Runner split refactor, Universal IR promotion, AutoPack, gfx908 port, megakernels | Already has the `universal_draft/` IR work in its worktrees; good at large, well-specified C++ changes in parallel worktrees |
| **Gemini Pro (A)** | **Long-context analyst** | Repo map, refactor list, hardware profiles, model advisor + catalog, docs | Huge context: whole-repo reads, cross-file audits, catalog scraping |
| **Gemini Pro (B)** | **Product surface** | vj-eval harness, Web UI, Windows client, OpenAPI/SDK clients | Frontend + Python tooling + test suites |
| **OpenCode Go** | **Bulk + hygiene** | Formatting, lint, CMake presets, packaging scripts, installer, error-message catalogue, test boilerplate, issue triage | Cheap, high-volume, well-bounded tasks |
| **You** | **Product owner + merge authority** | Approve contracts (Day 1), licensing, hardware orders, read the daily gate report, approve releases | The only role nobody can replace |

## Rules that make parallel agents work
1. **Contracts first.** Day 1 freezes `docs/CONTRACTS.md` + headers. Lanes code only against contracts. A contract change is a PR that only Claude (architect) opens and **you** approve.
2. **One issue = one branch = one worktree = one agent.** Branch name `lane/<lane>/<issue-id>-<slug>`. No agent edits files owned by another lane without opening a contract or ownership PR. `CODEOWNERS` encodes lane ownership.
3. **Small PRs** (target < 600 changed lines; the IR promotion is the exception and gets split by pass).
4. **Cross-vendor review.** The author's vendor never reviews its own PR: Codex PRs → Claude reviews; Claude PRs → Codex reviews; Gemini/OpenCode PRs → Claude or Codex. The reviewer runs the PR locally and posts a structured verdict (correctness, contract adherence, test evidence).
5. **CI is the gatekeeper, not trust.** Required checks: build (gfx906 + gfx908 targets), unit tests, ELF zero-spill audit, privacy audit, format/lint, and for runtime/kernel PRs a **rig job** result attached by the queue.
6. **Continuous merge queue** (v3.1): every green, reviewed PR auto-merges through the GitHub merge queue with the `gpu-smoke` check. The nightly whole-rig run gates the day; the conductor bisects and auto-reverts regressions. Work is pulled from the git task board (`tools/board.py`). See `04_HARNESS_RUNBOOK.md`.
7. **`AGENTS.md` at repo root** (in this folder) is loaded by every agent. It holds the gates, the forbidden actions and the rig rules.
8. **Nothing destructive without you:** no force-push to `main`, no release tags, no `pp_table`/VBIOS/power writes, no deleting branches other than the agent's own.

## The rig is the bottleneck: schedule it
- **Lock:** every job that opens `/dev/kfd` runs through `tools/rig_queue.sh` (flock-based, per-card locks + a whole-rig lock).
- **Daytime (08:00–22:00):** three independent **1-card lanes** (`--mask 0`, `1`, `2`) serve PR smoke tests (≈ 10–15 min each), so about 150 PR validations/day.
- **Nightly (22:00–08:00), whole rig:** full 3-card qualification (parity, perf, ECC, soak), then the vj-eval / `vegajet score` batch, ordered by the day's priority list.
- **Priority:** P0 regression bisect > P1 release gate > P2 lane-blocking PR > P3 eval batch > P4 exploratory bench.
- Results land as JSON in `rig-results/<date>/<job>.json`, and a bot comments them on the PR.

## Daily cadence (all times local)
| Time | What | Who |
|---|---|---|
| 08:00 | **Gate report** from the nightly run: perf, parity, ECC, eval deltas, failures + bisect pointers | Claude → you (5-minute read) |
| 08:15 | Re-plan: re-assign blocked lanes, rotate agents hitting usage windows | Claude, you approve |
| 08:30–22:00 | Lanes run; PRs open; cross-reviews; daytime rig queue | All agents |
| continuous | Merge queue (auto-merge when green + reviewed) | GitHub + conductor |
| 22:00 | Nightly queue starts | Rig |

## Usage-window management
- Keep a 2-deep backlog per agent so a rate-limited agent's lane is picked up by its backup: **Claude ↔ Codex** (systems), **Gemini A ↔ Gemini B** (analysis/UI), **OpenCode** as overflow for bounded tasks.
- Long reasoning tasks (IR, AutoCut CPU path, transports) start at the beginning of a fresh usage window.
- Each agent ends every session by writing a handoff note into its PR: status, next step, blockers. Any other agent can then continue.

> **v3.1 note:** day numbers in this playbook follow `03_ROADMAP_v3_SPRINT.md` (Phase A Days 1–2, Phase B gate night 10). Runtime operation lives in `04_HARNESS_RUNBOOK.md`.

## Briefs
Paste-ready briefs per lane are in `orchestration/briefs/`. Each one has the goal, contract files, owned paths, acceptance gates, rig needs and handoff format.
