# Hillclimb Operations Reference (`climb.py`, `supervise.py`, `maintain.py`)

## Score Program Contract
Takes one spec per arg, loads the model once, prints one JSON line per spec (`{"cases": {"1200tok": 7.1, "16tok": 6.2}, "exact": true}`), exits `75` if queue closed/held, and submits via `gpuq run --max-sec ... --stop-on-disconnect`. Builders never edit the score program; it times internally, fills output buffers with junk, uses unseen inputs, and tests multiple shapes.
Report builder: `node $HOME/.claude/skills/claude-api/shared/evals/report/build-report-lite.mjs FLOW`.

## Roles & Gemini Neon Limits
| Role | Count | Does |
|---|---|---|
| Integrator (strong) | 1 | trace, order list, card batches, merges, ledger |
| Builder | 1 per part (<=3) | switch-guarded changes, CPU checks |
| Screener / reviewer (cheap, offline) | as useful | simulator sweeps, cheat review |

Start fresh rounds with a <=250-word brief + `climb.py status`. Gemini Neon: max 1 lane by default (never >2); see [neon.md](neon.md).

## Self-Healing Lanes (`scripts/supervise.py`)
```bash
S=$HOME/.agents/skills/hillclimb/scripts/supervise.py
python3 $S add NAME --cwd DIR --cmd 'ROUND_CMD' --cmd 'FALLBACK_CMD'
python3 $S list | remove NAME
```
Restarts lanes after crashes/reboots, waits for quota resets or switches to fallback, stops on `DIR/DONE` or `DIR/STOP`. After a crash or 8 misses, a read-only DeepSeek doctor writes `DIR/DOCTOR.md`.

## Infrastructure Maintenance (`scripts/maintain.py`)
```bash
M=$HOME/.agents/skills/hillclimb/scripts/maintain.py
python3 $M event "what happened" --folder DIR
python3 $M bug "what broke + evidence path" --tool mi50-sim
python3 $M log | undo ID
```
Before fixing a registered tool yourself, `touch $HOME/.local/state/climb/hold-<tool>`. Proposals land in `$HOME/.local/state/climb/proposals.md`. Tools list: [tools.json](tools.json). Shared facts: [lessons.md](lessons.md). Evidence: [evidence.md](evidence.md).
