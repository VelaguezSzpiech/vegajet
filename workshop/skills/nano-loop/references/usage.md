# Nano Loop Detailed Usage, Shortcuts & Local Workers

## Design Checklist (before writing `loop.json`)
1. What is the result and what does good look like?
2. Pieces of work: many tries on one item, many separate items, or discovery queue?
3. How is a wrong answer caught? Prefer program `check` > `quoted` source > refutation `votes` > `duel`.
4. What carries forward to the next cycle (failures, open questions, findings)?
5. Stop condition: `until` goal or `progress` plateau.

## Shortcuts (no `loop.json` needed)
```bash
N=$HOME/.local/bin/nano-loop
$N improve RUN --task task.md --start f.py --check 'python3 check/score.py {}' --target 1 [--final-check 'python3 check/hidden.py {}']
$N map RUN --task task.md --items items.txt
$N find RUN --task task.md --material a.md b.py --focus "races;limits"
```

## Choosing a workflow

Use the shortcuts or compose a loop based on the actual dependencies. Leave the method open. Use `--effort auto` to raise effort after map failures. A failed item can take another approach with the verifier feedback. Completed items are checkpointed independently. Read failures.jsonl before escalating.

Use `--expected FILE` for exact line references or `--check 'checker {} {item}'` for an item-specific executable check. Command checks require a working Bubblewrap sandbox. An infrastructure failure is separate from answer quality. Grouping is optional and requires the 50-item parity and speed trial described in the [operating guide](/srv/dev/projects/vegajet-public-release/tools/swarm/WORKLOAD.md).

## Checks & Sandbox Limits
- A check script takes the candidate path and prints `{"score": 0.7, "notes": "..."}` as its last line (higher is better). Keep held-out cases outside the loop.
- Checks run without network, cards, or home folder (`<= 60 s` via `--check-sec`, `4 GB` RAM; use `--check-dir DIR` for extra readable folders).
- Server: without `--serve`, uses running Turbo server (`nano-delegate --turbo --status`); `--serve` claims all 3 cards (use `--q8` for Q8). Default `--hours 1`, `--rounds 20`, `--patience 4`. Exit `3` = no server.
- Tests (CPU-only): `python3 -B $HOME/.agents/skills/nano-loop/tests/test_nano_loop.py` and `test_flow.py`.

## Local Nano Workers & Code Review
- For interactive 1–4 fast/long chats, default to `nano-vibe-fast` and `nano-vibe-worker` through Vibe CLI, not `pi-nano` or `pi-swarm`; see `../../nano-swarm/references/vibe-workers.md`. The nano-loop backend itself keeps using `nano-delegate` (Fast for 1–4, `nano-swarm` for 5–10; Q8 default for the golden tier). All profiles share port `8137`; leave another user's server alone. Legacy direct guide: `/srv/dev-bulk/builds/m5n/SWARM.md`.
- Bug Hunt Bench: Nano high fixed 42.0/105 planted and 81.4 unplanted bugs (`$HOME/.agents/skills/nano-swarm/BUG-HUNT.md`); favor high effort, give source-backed checks, verify findings, and use DeepSeek V4.1 Flash 1214 for difficult cases.
