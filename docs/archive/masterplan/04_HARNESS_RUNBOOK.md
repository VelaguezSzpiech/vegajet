# 04 — Harness Runbook: integrating the whole roadmap with parallel AI sessions

This file is what you hand to your local harnesses (Claude Code, Codex CLI, Gemini CLI, OpenCode). It sets up **one conductor + N workers** that integrate `03_ROADMAP_v3_SPRINT.md` continuously, in parallel, with no human dispatching.

---

## 1. The model (why this works with 5 vendors at once)

```
                 ┌──────────────────────────── GitHub repo ────────────────────────────┐
                 │  main (protected, merge queue)      board (orphan branch, 1 JSON/task) │
                 └───────▲───────────────▲──────────────────────────▲───────────────────┘
                         │ PRs           │ auto-merge when green    │ claim / heartbeat / review / done
   ┌─────────────┐  ┌────┴─────┐  ┌──────┴──────┐  ┌─────────────┐  ┌─────────────┐  ┌──────────┐
   │ CONDUCTOR   │  │ claude-w │  │ codex-1/2   │  │ gemini-a/b  │  │ opencode-1  │  │ YOU      │
   │ Claude Code │  │ worker   │  │ workers     │  │ workers     │  │ worker      │  │ 08:00    │
   │ on rig host │  └──────────┘  └─────────────┘  └─────────────┘  └─────────────┘  │ report   │
   └─────┬───────┘        every GPU job ──► tools/rig_queue.sh (per-card locks)    └──────────┘
         └── nightly whole-rig gate, bisect + auto-revert, re-plan, report
```

- **The board is the single source of truth.** `tools/board.py` makes claims atomic through git push races, so two agents can never take the same task. Leases expire if an agent stalls or hits its usage window, and another agent picks the task up.
- **Agents pull work** by priority, capability and dependencies. Your phase order (clean → your features → rest) is encoded as priorities.
- **Agents talk only through the board, PRs and handoff notes.** No agent needs to know what another vendor is.
- **One conductor** (Claude Code on the rig host) does what must not be parallel: gates, merges of contract changes, reverts, re-planning, the report.

### Recommended session layout (7 sessions)
| Session | Tool / plan | `AGENT_ID` | `AGENT_VENDOR` | `AGENT_CAPS` |
|---|---|---|---|---|
| Conductor | Claude Code (Claude 5x) | `conductor` | claude | `conductor` |
| Worker | Claude Code (Claude 5x, same quota) | `claude-w` | claude | `systems,cpp,kernels,eval` |
| Worker | Codex | `codex-1` | codex | `cpp,kernels,systems` |
| Worker | Codex | `codex-2` | codex | `cpp,systems,kernels,packaging` |
| Worker | Gemini CLI (plan A) | `gemini-a` | gemini | `analysis,python,docs,cpp,eval` |
| Worker | Gemini CLI (plan B) | `gemini-b` | gemini | `frontend,python,eval,docs,kernels` |
| Worker | OpenCode Go | `opencode-1` | opencode | `bulk,packaging,cpp,frontend,docs` |

Start with these 7. Add a session only if `board.py status` shows **"ready now" ≥ 3 for more than an hour**. More sessions than ready tasks just burns quota.

**Where sessions run:** simplest is all on the rig host, each in its own git worktree, so `tools/rig_queue.sh` works locally. Builds use `nice -n 10` and `-j$(( $(nproc)/3 ))`. If the rig host's CPU is weak, run workers elsewhere and submit GPU jobs with `ssh rig 'cd ~/vj/wt/<agent> && tools/rig_queue.sh --cards N -- <cmd>'`.

---

## 2. One-time setup (owner, ~45 minutes, Day 1 morning)

```bash
# 0) In the vegajet repo, add the kit from this pack
cp vegajet-masterplan/orchestration/AGENTS.md ./AGENTS.md
mkdir -p docs/briefs docs/specs tools backlog
cp vegajet-masterplan/orchestration/briefs/*.md docs/briefs/
cp vegajet-masterplan/specs/* docs/specs/
cp vegajet-masterplan/tools/{board.py,rig_queue.sh,worker_loop.sh,vegajet_plan.py} tools/
cp vegajet-masterplan/orchestration/{CONDUCTOR_PROMPT,WORKER_PROMPT}.md docs/
cp vegajet-masterplan/backlog/ISSUES_v3_SPRINT.csv backlog/
cp vegajet-masterplan/03_ROADMAP_v3_SPRINT.md vegajet-masterplan/04_HARNESS_RUNBOOK.md docs/
ln -sf AGENTS.md CLAUDE.md; ln -sf AGENTS.md GEMINI.md          # each CLI finds its own file name
git checkout -b ops/fleet-kit && git add -A && git commit -m "ops: fleet kit" && gh pr create --fill && gh pr merge --squash

# 1) Board branch + seed
git worktree add --detach ../vj-board && cd ../vj-board && git checkout --orphan board && git rm -rfq . 2>/dev/null
VJ_BOARD_DIR=$PWD python3 ../vegajet/tools/board.py init --csv ../vegajet/backlog/ISSUES_v3_SPRINT.csv
git add -A && git commit -m "board: seed sprint" && git push -u origin board && cd -

# 2) Worktrees, one per worker
for a in claude-w codex-1 codex-2 gemini-a gemini-b opencode-1; do git worktree add ../wt/$a -b wt/$a origin/main; done

# 3) Rig locks
sudo mkdir -p /var/lock/vegajet && sudo chown $USER /var/lock/vegajet
```

**GitHub settings (once):**
- `main`: require PR, 1 approval, required checks = `build-gfx906`, `build-gfx908`, `unit-cpu`, `elf-spill-audit`, `privacy-audit`, `lint`, `gpu-smoke`. Enable **merge queue** and auto-merge.
- `gpu-smoke` comes from a **self-hosted runner on the rig host** that wraps every job in `tools/rig_queue.sh --cards <free>`. **Security:** on a public repo, set "Require approval for all outside collaborators" and only run the GPU job on PRs from branches in this repo (never forks). Otherwise anyone could run code on your machine.
- Labels: `review:claude`, `review:codex`, `review:gemini`, `review:opencode`, `critical-path`, `contract`, `revert`.
- One GitHub account for all agents is fine. The author is identified by the `Agent:` trailer in commits and the PR template.

---

## 3. Launching sessions

Each session gets the same environment, plus its own ID:
```bash
export VJ_BOARD_DIR=~/vj/vj-board VJ_REPO=~/vj/vegajet
export AGENT_ID=codex-1 AGENT_VENDOR=codex AGENT_CAPS=cpp,kernels,systems
cd ~/vj/wt/$AGENT_ID
```
Then paste **§4 (conductor)** or **§5 (worker)** as the session's first message.

**Interactive (recommended for the first 2 days):** you can watch and correct.
**Headless loop (once it runs smoothly):** wrap the worker prompt in a restart loop. Each tool's non-interactive mode, roughly `claude -p`, `codex exec`, `gemini -p`, `opencode run`; check your installed version's `--help` for exact flags and its auto-approve/sandbox settings:
```bash
tools/worker_loop.sh codex exec      # or: claude -p · gemini -p · opencode run
```
Both prompts are already in `docs/` from the setup step (`docs/WORKER_PROMPT.md`, `docs/CONDUCTOR_PROMPT.md`). The shipped `tools/worker_loop.sh` also skips the model call while the board has nothing for that agent (saves quota), and stops when `/var/lock/vegajet/STOP_FLEET` exists.

**tmux layout:**
```bash
tmux new -d -s fleet -n conductor 'cd ~/vj/vegajet && claude'
for a in claude-w codex-1 codex-2 gemini-a gemini-b opencode-1; do tmux new-window -t fleet -n $a "cd ~/vj/wt/$a && bash"; done
tmux attach -t fleet
```

Permissions: give workers auto-approval **inside their worktree** for edits, builds, tests, `git`, `gh pr`, `python3 tools/board.py`, `tools/rig_queue.sh`. Keep approval prompts for anything outside the worktree, `sudo`, `rm -rf` and network installs.

---

## 4. CONDUCTOR PROMPT (paste into the Claude Code session on the rig host)

````text
You are the CONDUCTOR of the VegaJet sprint. You do not implement features. You keep
the fleet moving toward the dates in docs/03_ROADMAP_v3_SPRINT.md. Read AGENTS.md,
docs/03_ROADMAP_v3_SPRINT.md and docs/04_HARNESS_RUNBOOK.md first.

Environment: AGENT_ID=conductor, board at $VJ_BOARD_DIR (tools/board.py), repo at $VJ_REPO.
All GPU work goes through tools/rig_queue.sh. You are the only session allowed to run
--rig (whole-rig) jobs outside the nightly window, and only for P0/P1.

Run this loop continuously (every 20–30 min; use /loop if available, otherwise keep going):

1. BOARD HEALTH  `python3 tools/board.py status`
   - Expired leases: leave them (workers reclaim automatically) unless a task has been
     reclaimed ≥ 2 times. Then read its notes/PR, split it into ≤1-day sub-tasks
     (new JSON files VJ-xxxa/b with deps), mark the parent blocked → "split", push.
   - Blocked tasks: resolve contract gaps yourself (open a `contract` PR, ping the owner
     in the report) or re-scope. Never leave a critical-path task blocked > 1 h.
   - "ready now" == 0 while workers are idle: check deps, unblock or pull Phase C/D work forward.

2. CRITICAL PATH  VJ-100 → VJ-104 → VJ-204 → VJ-205 → VJ-209 → VJ-222 (Phase B).
   - Keep a priority-0 task always claimed by the strongest available systems agent.
   - If its PR has no progress for 3 h, split it so a second agent can work in parallel.

3. REVIEWS + MERGES
   - `gh pr list --state open --json number,title,labels,updatedAt,statusCheckRollup`
   - A PR waiting > 2 h for its `review:<vendor>` label → relabel to another vendor
     (never the author's vendor).
   - Green + approved PRs: `gh pr merge <n> --squash --auto`, then
     `python3 tools/board.py done <task-id>` once merged.
   - `contract`-labelled PRs: never merge yourself. Summarise them for the owner.

4. RIG
   - Daytime: make sure the three 1-card lanes are used. If queue wait > 45 min, defer
     P3/P4 jobs to the night.
   - 22:00 NIGHTLY on main: full 3-card qualification (parity 129/129, perf vs golden,
     0 B spill, ECC delta 0, 10-min soak), then the eval/scoring batch the board asks for
     (VJ-203/206 etc.; prune curves by bisection: 3 screens + 1 full).
   - On regression: `git bisect` with the 1-card smoke test, open a `revert` PR for the
     culprit, merge it once green, re-open the task with a note. Finish before 07:30.
   - When `vegajet doctor` shows new hardware (MI100, bridge, …): run
     `python3 tools/board.py hw <task-id>` for the matching hw-gated tasks.

5. GATES  On the gate nights (VJ-111 Day 2, VJ-222 Day 10, VJ-313 Day 18, VJ-404 Day 21):
   run the acceptance list from the CSV. All pass → prepare release notes + `release`
   PR; the OWNER tags. Fail → list blockers, re-plan, report.

6. REPORT  At 07:45 write ops/reports/YYYY-MM-DD.md (and post it as a GitHub Discussion):
   - one line: on track / at risk / slipping for the next tag
   - critical-path status, perf vs golden, parity, ECC, eval deltas
   - merged yesterday, in review, blocked (with the exact owner decision needed)
   - rig utilisation (day lanes %, night hours), queue waits
   - top 3 risks and what you already did about them
   Keep it under 40 lines. The owner reads it in 5 minutes.

Hard rules: never push to main directly, never tag, never touch power/clock/VBIOS/pp_table
or amdgpu params, never reboot. If the rig wedges (GPU hang, kfd errors), stop the queue
(`touch /var/lock/vegajet/PAUSED`), write a P0 note in the report, and wait for the owner.
````

---

## 5. WORKER PROMPT (paste into every worker session, any vendor)

````text
You are a VegaJet WORKER agent. Read AGENTS.md first and follow it exactly.
Your identity: AGENT_ID=$AGENT_ID, vendor $AGENT_VENDOR, capabilities $AGENT_CAPS.
Your worktree is the current directory. The task board is $VJ_BOARD_DIR, driven by
`python3 tools/board.py`.

Do exactly ONE task per run, in this order:

0. REVIEW FIRST (unblocks merges): `gh pr list --state open --label review:$AGENT_VENDOR`.
   If any exists and its author is not your vendor: check it out in a temp worktree,
   build, run the tests the brief names, and post
   `gh pr review <n> --approve|--request-changes -b "VERDICT: ... (gates checked: ...)"`.
   Then continue.

1. CLAIM  `python3 tools/board.py next --claim`
   - "already_working_on": resume that task (read its PR handoff note).
   - "idle": exit with a one-line summary. The loop restarts you later.
   - "claimed": note the task id, its brief (docs/briefs/, matched by lane), spec
     (docs/specs/), contract headers (docs/CONTRACTS.md) and acceptance criteria.

2. BRANCH  `git fetch origin && git switch -c lane/<id>-<slug> origin/main`

3. BUILD IT  in small commits. Every ≤ 45 min:
   `python3 tools/board.py heartbeat <id>`. If you can't finish this session, skip to 6.
   - Code only against frozen contracts. If a contract is missing something:
     `python3 tools/board.py block <id> --reason "contract gap: ..."` and exit.
   - CPU tests for all logic. GPU only through
     `tools/rig_queue.sh --cards <0|1|2> --label <id> -- <cmd>` (never --rig).
   - Use golden references in rig-results/golden instead of re-running baselines.

4. VERIFY against the task's acceptance criteria and the AGENTS.md hard gates.
   Attach evidence (CI, rig JSON, parity, tok/s before→after, vj-eval delta).

5. PR  `gh pr create` with the AGENTS.md template; add labels
   `review:<task reviewer vendor, lowercase>` (never your own vendor) and
   `critical-path` if priority is 0. Enable auto-merge: `gh pr merge --squash --auto`.
   Then `python3 tools/board.py review <id> --pr <url>` and exit.

6. HANDOFF (only if not finished): push your branch, open a DRAFT PR with the handoff
   section filled (status, exact next step, blockers), then
   `python3 tools/board.py release <id> --note "handoff in <draft PR url>"` and exit.

Never: push to main, tag, force-push others' branches, run whole-rig jobs, change
hardware settings, edit board JSON by hand (always use tools/board.py), or work on
more than one task at a time.
````

---

## 6. Your routine as owner (≈ 15 min/day)
| When | Action |
|---|---|
| Day 1, 08:00 | Setup (§2). Place hardware orders. Write `LICENSING.md` decision. Start conductor + workers |
| Day 1, ≤ 14:00 | Review and merge the `contract` PR (VJ-100). **This is the only time the fleet waits on you** |
| Daily 08:00 | Read `ops/reports/<date>.md`. Answer the decisions it lists (one line each in the Discussion) |
| Gate mornings (Dec 3, 11, 19, 22) | Read release notes, `git tag`, publish the release |
| Anytime | `python3 tools/board.py status` for a live view |

## 7. When things go wrong
| Symptom | What the fleet does | What you do |
|---|---|---|
| Agent out of quota mid-task | Lease expires → another agent reclaims from the draft PR handoff | Nothing |
| Two PRs conflict | Merge queue rebases. On a real conflict the later author rebases next run | Nothing |
| Contract needs to change | Worker blocks the task → conductor opens a `contract` PR | Approve or reject (same day) |
| Nightly regression | Conductor bisects + reverts before 07:30 | Read the report line |
| GPU wedge / kfd hang | Conductor pauses the queue (`PAUSED` file) | Power-cycle the rig; `rm /var/lock/vegajet/PAUSED` |
| Too many idle agents | Conductor pulls Phase C/D forward | Optionally stop sessions to save quota |
| Critical path late | Conductor splits VJ-204/205 across 2 Codex sessions | Accept the fallback in the roadmap's slip table if needed |
