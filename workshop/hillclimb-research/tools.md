# Speed hillclimbing tools on this workstation (surveyed 2026-12-26, about 01:05)

Method: read source and state only. Nothing was run that writes, starts agents or uses gpuq submission. Files change hourly, so line numbers may drift. Failure behaviour is read from code unless marked **observed**.

Paths: `DS`=/srv/dev/projects/ds41-iq1m, `HY`=/srv/dev/projects/hy41-flash, `Q`=/srv/dev/projects/qwen4-race/lanes, `IG`=/srv/dev/projects/irongate, `VJ`=/srv/dev-bulk/vj-ds41-swarm/repo/tools, `AR`=/usr/local/bin/agent-reboot.

## 1. Inventory

### DeepSeek (project-specific)
| Tool and call | What it does; hard-coded | On failure |
|---|---|---|
| `DS/loop.py LANE [STEP]` | MEASURE>RANK>LOOKUP>PROVE>CPU>CARD>LEARN ledger in `LANE/work/LOOP.tsv`, `LEARNED.tsv`. ms thresholds, `clmega` | Refuses with exit 1. A short line crashes it (l.19) |
| `DS/card.sh -d .. [-p SLUG \| -m KIND] NAME -- CMD` | Gates, queue, guard, log, `CARD-LOG.tsv`. Lane names, 40 GiB RAM, `guarded.py` from a live copy on dev-bulk | Exit 2-8; retries "queue closed" 20 times (l.42); rc=90 if change inactive |
| `DS/card_gate.py` (called by card.sh) | Proof, rate limits, one-card-first. Lane lists, dated one-off exceptions (l.73-75), `TRACK` | Exit 1, logged in `GATE-REFUSALS.tsv`. Ledger write errors swallowed (l.18, 37) |
| `preflight.py`, `fault_gate.py check\|record\|release`, `sim_version.py`, `settle.sh` | Missing files and kernels; blocks a binary that page-faulted; stale simulator; 10 s settle | Refuse before queueing. fault_gate has a proof-based release |
| `DS/gate/merge_gate.py REPO BASE HEAD`, `gate/run_check.py` | Every hot-path commit needs a proof; MODEL and FORMATS are DeepSeek (l.20-23) | Reject |
| `DS/pi-lane.sh LANE [brief\|work\|all]`, `E=ds\|neon\|astra` | Up to 60 rounds, context pack, quota files, engine stand-in with handover, audit before DONE | Two rounds under 60 s: BLOCKED, loop ends (l.46). No round timeout, no lock |
| `DS/check-lane.sh LANE` | Post-round checks: skills read, merge gate, something built, ledger moved | Sends the round back |
| `run-lane.sh`, `run-agy.sh`, `resume-lanes*.sh` | Older Neon-only runners, fixed lane lists | Superseded |
| `overnight-status.sh` | ALIVE/DEAD/BLOCKED/RATE_LIMITED, temps, HUNG jobs | Reports only; lane list (l.4) no longer matches `TRACK` |
| `main/work/overnight/` | `disk-guard.sh` (stops lanes under 12 GB, caps logs), `ds-again.sh`, `astra-start.sh`, `after-crash.sh`, `quiet.py`, `goal_paths.py` | disk-guard was **not running**; its lane list is stale (l.4) |

Also live: `/srv/dev-bulk/builds/ds41-iq1m-astra/climb.sh 1|2|3` (codex `exec`, stops under 42 GB free or after three short rounds; no timeout or quota handling).

### Hy4.1 (project-specific; diverged copy of DeepSeek's)
| Tool | Notes | On failure |
|---|---|---|
| `HY/loop.py LANE [STEP]`, `loop.py all` | Same steps, µs; also gates card.sh (unevaluated run blocks) | Exit 7 |
| `HY/card.sh`, `card_gate.py LANE SLUG` | Smaller gate, 200 µs, `hy41_iq3s_tp3`; `lanes.cards` allow-list | Page fault: writes `NO-CARDS` / `CARDS_DOWN` (l.45-47), cleared by the coordinator |
| `astra-lane.sh`, `neon-lane.sh LANE [30]` (`ds-lane.sh` same family) | Round loop, inline checks, ≥10 scored variants (astra) | Rate limit: sleep 600, uses up a round; 3 short rounds: exit |
| `lane-start.sh ENGINE LANE` | Transient user unit, 1 GB cap; skips if a unit is active | No Restart= |
| `targets_watch.sh` | Rewrites TARGETS.md; restarts lanes in `lanes.active`, max 20 (l.11-13) | Ends after 10 h. `lanes.active` is **empty**, so it restarts nothing |
| `night_watch.sh` | Exits to wake the coordinator: card stop, queue closed, disk under 8 GB, result, 40 min | Needs a live coordinator to restart it |
| `light.sh`, `sim.sh`, `heavy.sh`, `memguard.sh`, `quiet.sh`, `disk_yield.sh`, `hwlog.sh`, `memlog.sh` | CPU/RAM slots, cgroup caps, pause during timing, telemetry. Slot idea is general | Wait or kill; watchers are unsupervised |
| `CLIMB.md` | Prose climb: score command first, 10 variants a round, change structure after 8 misses, READY in another lane's inbox | Nothing enforces it except the variant count |

### Qwen4 lanes (`Q`; small and closest to reusable)
- `lane.sh LANE [N] [extra]`: pi rounds, `flock` (l.4), `timeout 5400` (l.7). A quota word in the log tail **ends** the lane (l.12), even if the answer merely mentions it.
- `climb.sh LANE [60]`: same, but waits 20 min on quota (l.15); ends on BLOCKED or three short rounds; `STOP` file.
- `checkin.sh`: one-screen status. Report only. `reaper.sh`: kills `pi` hung after its final answer; lane names fixed (l.4).
- `bin/gpuq`: one card job per session via `flock`. **General**.
- `ab.sh LANE "SW=1" "why" [short|long]`: paired old/new/old/new in one load, adds `SCORES.tsv` with commit and same-bits. Model, kernel dir, plan string fixed. Best score pattern here. Prints FAILED on bad output.
- `hbuild.sh`, `kbuild.sh` (build and strict gate); `CLIMB.md`, `COMMON.md`, `ACCESS.md` (rules).

### IronGate (`IG`; nearly general)
| Tool | Use | Coupling / failure |
|---|---|---|
| `sim/forecast PROG ARGS` (`SUMMARY=x.json`) | Runs real .hsaco on the CPU; time and bits | gfx906 only; slot lock special-cases ds41 (l.4-5). Unknown instruction or bad address: rc=70. Too fast 5-20 %; no card exchange |
| `sim/VERSIONS` | Accepted simulator versions, by hand | Gates read it |
| `sim/engine.py TRACE MODDIR`, `judge_model.py`, `calib.py` | Trace against forecast; calibration | Manual |
| `judge.py KIND NOW_US COUNT JSON`, `plan.py MODEL_DIR` | What a change may be worth; floor from GGUF/safetensors | No model names, but import **DS's** gate (judge l.8, plan l.14, check l.6) |

`DS/gate/math_engine` (`iron-rule`) exists as two differing copies (DS, HY).

### VegaJet repo tools (`VJ`; VegaJet-repo general, not used by any lane script read)
- `vj_loop.py --worker-cmd CMD --max-iters N`: detached worktree, time-limited worker, scope check, paired parent baseline, tiered gates, `--ff-only` keep, else archive plus retry feedback; plateau after 5 non-passes; single-instance flock. Any error returns ENV_BLOCKER, worktrees are removed. **The most self-healing design here**, but needs CMake/Ninja, `docs/specs`, `state/vj_opt.db`.
- `vj_judge.py --tier 0-3`: build/ISA, parity, speed, review; exit 0-4, wall deadline.
- `vj_orchestrate.py`: picks next spec by X-Ray findings. `vj_pack_task.py`: writes worker-neutral TASK.md with protected paths (VegaJet lists).

### System and skills
- `gpuq` (general): queue, `--max-sec`, `--stop-on-disconnect`, safety latch, `gpuq recover`, `hold_diagnose.py --release`, `gpuq-recover.timer`, `gpuq-faultguard` (blocks lanes), `gpuq-card-reset.path` (automatic single-card reset; refuses after limits, then reboot).
- `AR request\|restore\|snapshot\|status\|doctor`: snapshot every ~2 min; restore resumes agent sessions, relaunches loose processes, starts recorded units, containers; loop limits (3 reboots per 6 h).
- Skills: `irongate-loop` (loop rules; points at the two loop.py), `mi50-lead` (leading, queue rules), `agent-cli` (engine commands; no timeout/quota guidance), `agent-audit-loop` (general), `mri-export` (`export.sh CONFIG OUT`, general with config), `vegajet` (map), `moat-cuda-to-rocm` (porting).

## 2. Failure modes

D = detected automatically, R = repaired automatically.

| Failure | D | R | Evidence |
|---|---|---|---|
| Agent out of quota | partly | **partly** | DS fails over DeepSeek<->Neon (pi-lane l.23-36); Astra just sleeps 20 min x30 (l.35). HY sleeps, burns rounds (astra-lane l.12). `lane.sh` exits (l.12). codex climb.sh: none, three short rounds end it. Coordinator out of quota: nothing |
| Hung card job | yes | yes | `--max-sec`, card reset path; `overnight-status.sh:22` only prints |
| Hung agent round | no, except Qwen | Qwen only | Timeout only in Q (lane l.7, climb l.7). pi-lane, astra/neon-lane, codex climb: none |
| Dead lane | partly | **mostly no** | HY targets_watch restarts (10 h, 20 tries, list empty). DS: status prints DEAD (l.8-9). Q: checkin l.5 reports. Lanes end for good on BLOCKED / short rounds. Units lack Restart= |
| Dead watcher or coordinator | no | no | night_watch, targets_watch (10 h), hwlog (12 h), disk-guard expire or are absent; nothing watches them |
| Reboot | yes | **partial** | **Observed** `last-restore.md` (12-25 11:22): `ds41-lane-*`, `hy41-neon-*`, `ds41-quiet`: "Unit not found" (transient units; AR treats `.service` as self-restoring l.146-149, then only `start`s them l.741). Desktop coordinators "kept", **no resume prompt** (l.730-732). Scope lanes relaunched loose: no unit or memory cap, so unit checks (lane-start l.4) miss them and can start a duplicate; pi-lane/astra-lane have no lock. Child commands are only listed to the agent (l.404) |
| Stale base | no | no | Only commit hash is logged (DS card.sh:48, ab.sh l.15). check-lane l.6 gates the diff against merge-base, not freshness. Waiting jobs on old base: manual `gpuq cancel` (mi50-lead). Q: "git merge each round" is prose |
| Corrupt log | **no** | no | loop.py l.19 (both) and card_gate l.87/140 index `x[2]` unguarded: one short line blocks a lane. Appends unlocked across lanes |
| Missing log | **no** | no | `rows()` returns [] (card_gate l.31, loop l.16): rate, repeat and fault limits silently reset |
| Run killed before logging | no | no | CARD-LOG row is written only after the run (card.sh l.48); limits and LEARN never see it |
| Queue status unreadable | no | no | DS per-lane queue limits count 0, fail open (card.sh l.28, 33) |
| Disk full | partly | partly (stop, not clean) | disk-guard not running; night_watch only exits; codex climb stops. Gate passes unrecorded (card_gate l.37). `/srv/dev` 31 GB free, `/` 87 GB. No cleanup of builds |
| Simulator stale | yes | no | Refused (sim_version.py; HY card_gate l.30-36). VERSIONS hand-maintained; hard-coded slug and mtime exceptions. Re-simulation manual |
| Simulator wrong | partly | no | Known misses in sim/README; card run is the only check; LEARN >15 % "tell clrule" is prose |
| Gate bug | no | no | Edited in place under live lanes (many `.bak-*`); no pre-activation self-test seen in the call path. A crash fails closed and stops every lane; a logic error fails open. Two diverged copies |
| Card page fault / hang | yes | card yes, lane no | faultguard and reset; HY `NO-CARDS` waits for coordinator |
| Measurement invalid (change inactive, heat) | yes | n/a | run_check rc=90 (DS only); guarded.py stops on temperature |
| Climb keeps a regression or wrong bits | partly | only vj_loop | Lanes keep/revert by prompt (CLIMB.md); vj_loop promotes only judged diffs |

## 3. Smallest set of general pieces

One **project manifest** holds everything now hard-coded (paths, lanes, engine order, model and format facts, floors, thresholds, build, score command, card counts, simulator). Then:

1. **Lane supervisor**: one runner plus an enabled (persistent) systemd timer that reconciles a desired-lanes file. Per lane: flock, round timeout, quota parse and failover, backoff instead of exit, heartbeat, expiry of BLOCKED; also supervises watchers and wakes or replaces the coordinator. Start from `climb.sh` + pi-lane quota code + targets_watch.
2. **Ledger**: one locked, append-only, schema-checked log with a "started" record before each run; bad lines quarantined, missing file fails closed; loop state derived from it.
3. **Card runner**: one card.sh: preflight, fault block, disk floor, base freshness (and cancel stale waiters), guard, run_check, ledger.
4. **Gate package**: one copy of iron-rule, merge gate and simulator check in IG, model facts and exceptions as data, known-good/known-bad self-test that must pass before a new version goes live.
5. **Score and keep**: project gives `score VARIANT -> {value, bits_equal}`; the core does paired compare, keep or revert in a worktree, plateau detection (ideas from vj_loop and ab.sh).

Unhandled today: coordinator death/quota/no resume after reboot; lane units lost on reboot and possible duplicates; hung agent rounds (DS, HY); permanent lane exit; stale base; corrupt, missing or partial ledgers; disk-full prevention; gate bugs; expired watchers.
