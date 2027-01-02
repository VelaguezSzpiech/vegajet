# VegaJet agent docs and skills: audit, 2026-12-26

Scope: global rules and skills of Claude Code, Codex, agy and pi, the VegaJet guides, and Claude memory. Target: current Claude models (claude-api skill, prompt audit). Project briefs of running work (COMMON.md, TRIALS.md, lane scripts) were read in part and not changed.

Loading was checked with one prompt per CLI (claude, pi, codex, agy, agy1): each named the shared file and the `vegajet` skill. The audit did not measure whether the changes make agents work better.

## Found and fixed

| Finding | Evidence | Fix |
|---|---|---|
| agy got no rules or skills | runs with `HOME=~/.agui/agui1` / `agui2`, which had no GEMINI.md, AGENTS.md or skills | linked into both profiles |
| pi got no global rules (no GPU queue, storage or reboot rules) | no `~/.pi/agent/AGENTS.md` | linked |
| Four rule files had drifted apart | GEMINI.md had no reboot or card-reset rule | one file, `~/.agents/AGENTS.md` |
| GEMINI.md ordered an outdated DeepSeek 1214 recipe as mandatory | two of its "mandatory read" files do not exist; the current pack is GIGA FITQ | section removed (in the backup) |
| Reinstalling agent-reboot would have dropped the "reset only that card" rule | `AGENT_INSTRUCTIONS.md` was older than the installed block; `sed -i` would also have broken the links | template updated, installer writes to the shared file |
| Stated shutdown timeout was wrong | "4 minutes" against an installed `JobTimeoutSec=90s` | 90 s |
| 12 "Moved" stub skills | each only pointed to another file | moved to the backup |
| Claude had no VegaJet entry point | `vegajet` skill not linked | all shared skills linked |
| `vegajet` skill knew only the old DeepSeek engine | no Qwen4, Hy4.1, IQ1_S, Nano or release folder | rewritten as a map without speed numbers |
| Audit skill pointed at a superseded routing policy | `SWARM_ROUTING_POLICY.md`: "No DeepSeek lanes" | follows the project's current order |
| Documented agy command did not work | `agy -p --model X` takes `--model` as the prompt | corrected in `agent-cli` |
| 12 superseded agent-order notes in Claude memory | contradicting lane counts and engines | merged into two |

New skill `agent-cli` holds the CLI launch commands that only agy had before. `mri-export` moved to the shared folder.

## Left for you

1. `mi50-lead` states "at most 3 workers, no races" as a general rule. It was an order for the DeepSeek session only, and your Hy4.1 orders ask for racers.
2. Public GitHub `main` still has the older agent docs. The 2026-12-22 rewrite (`de4ef55`) is not in it.
3. The main VegaJet repository lives in `/srv/dev-bulk`, the drive for build trees.
4. Its `AGENTS.md` says to ask before any device reset; your card-fault rule says to reset a hung card without asking.
5. The Codex model list in `CLAUDE.md` is dated 2026-11-12; pi already lists `gpt-6.2-*` and `gpt-6.3-astra`.
6. `/srv/dev-bulk/vj-ds41-swarm/SWARM_ROUTING_POLICY.md` is outdated but still on disk.
7. Not touched: opencode, OMP and Hermes instruction files.

## Undo

Originals: `$HOME/.agents/backup-20261226-consolidation/before.tar.gz`; removed skills in `removed/`, the two agent-reboot files in `other/`.
