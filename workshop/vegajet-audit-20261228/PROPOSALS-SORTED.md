# Repair proposals, sorted on 28 December 2026, 22:10

125 entries in `~/.local/state/climb/proposals.md`. Sorted by reading each entry, not by rerunning its bug. Nothing was deleted there.

| Group | Entries |
|---|---|
| Already fixed, or no change needed | about 16 |
| Files no longer exist, or another project | 9 |
| Experiment files of one lane or one Nano session, most repaired there at once | nearly all of the other 100 |
| Shared tools, still open | below |

**Still open**
- `irongate/sim/calib.py` needs a deleted session folder. A healer has it. `vj accuracy` does not need it.
- Pi: OpenCode Go reached its monthly DeepSeek limit.
- `qwen4-race/lanes/ab.sh` writes its score list outside the lane. The lanes are closed, so it stays.

**One cause came up six times:** a script was edited while bash was still running it. Rule added to the skill `vegajet`: write to a temporary file and `mv` it over the old one, or run a copy.
