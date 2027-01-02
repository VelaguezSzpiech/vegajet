---
name: nano-loop
description: Builds and runs a loop of free local Mistral 5 Nano Turbo workers (up to ten at once) for any request - research, writing, code, planning, decisions, extraction, review, brainstorming, bulk work. The loop is composed for the request from building blocks (ask, check, vote, keep, branch, repeat, choose the next move) and can be changed while it runs. Use when asked to loop Nano or the local agents, use the free swarm on a bigger task, let local agents work for a long time, or improve something automatically. For one question or one batch use nano-swarm. For GPU or engine speed use hillclimb.
---

# Nano loop: build the loop the request needs

One Nano answer is often good and sometimes wrong. The workers cost nothing, so a loop makes many tries, throws away what fails, and feeds what it learned into the next cycle. **The checks decide the quality, not the number of cycles.**

You are the coordinator: you design the loop, write the prompts and checks, steer it, and review the result. Workers see only the text in their prompt. They cannot open files, use tools or browse.

## 1. Design it from the request
Answer these five questions, then write `loop.json`. Do not squeeze the request into a standard form.
1. **What is the result,** and what does a good one look like?
2. **What are the pieces of work?** One thing tried many ways, many separate things, or work that uncovers more work?
3. **How is a wrong answer noticed?** Best first: a program (`check`), an exact quote from the source (`quoted`), several workers who try to refute it (`votes`), blind comparison (`duel`). Votes are weak evidence: Nano cannot reliably judge what it cannot do itself.
4. **What should the next cycle know** that this one did not? Failures, open questions, what is already found.
5. **When is it done?** A goal (`until`), or no more progress (`progress`).

Read [building blocks](references/building-blocks.md) for the steps, patterns and tested examples. Most requests need 5 to 10 steps. If the path is not known in advance, use `choose` or a work queue instead of guessing it.

Tell the user in two or three sentences what your loop does and how it checks itself. Ask only if the goal is unclear.

## 2. Run it
```bash
N=$HOME/.local/bin/nano-loop
$N verify loop.json                                                              # finds mistakes, uses no worker
$N run RUN --task task.md --context facts.md --loop loop.json --serve --detach   # RUN = new folder for this job
$N status RUN     $N note RUN "hint for all workers"     $N stop RUN
```
`task.md` must stand alone: goal, exact output format, limits, one good example.
- **Server:** without `--serve` the loop only uses a running Turbo server (`nano-delegate --turbo --status`). With `--serve` it starts one when the cards are free, starts it again after each 30-minute lease and stops it at the end. It never interrupts another job or a server with the other profile. `--serve` takes all three cards, so use it only when the user asked for local work now. `--q8` uses the default server instead of Turbo.
- **Time:** default `--hours 1`, 20 cycles (`--rounds`), stops after 4 cycles without progress (`--patience`). Tokens are free, the cards are shared: give more hours only when no other GPU work waits.
- **Background:** use `--detach`, since a harness ends long commands. The same command continues a stopped run. Exit 3 means no server; the state is safe.

## 3. Steer it while it runs
Look at `status` and `state.json` after the first two cycles. If it does not get better, the design is usually the problem, not the workers.
- Small correction: `note`.
- Wrong step, prompt or check: **edit `loop.json` while it runs.** It is read again before every cycle, results so far stay. A faulty file is ignored and named in the log.
- Wrong task or material: new folder.

## 4. Shortcuts
Ready loops for three frequent cases, no loop file needed:
```bash
$N improve RUN --task task.md --start f.py --check 'python3 check/score.py {}' --target 1 [--final-check 'python3 check/hidden.py {}']   # or --criteria "..."
$N map RUN --task task.md --items items.txt                        # same task per line, checked, up to 3 tries
$N find RUN --task task.md --material a.md b.py --focus "races;limits"   # until nothing new comes
```

## 5. Checks
A check is a script in a folder of its own. It gets the path of the version and prints as its last line `{"score": 0.7, "notes": "input 3: expected 12, got 11"}`; higher is better. The notes go to the workers, so say exactly what failed, and give partial scores. Keep some test cases out of it and try them yourself at the end: a loop learns to satisfy the cases it is shown.

## 6. Review before use
Results: the `output` files (or `best.*`, `results.jsonl`, `findings.md`), with `summary.json`. Nothing is applied to a project by itself.
- Read the result yourself and run the project's real tests. Look at every failed item and a sample of the accepted ones. Confirm claims in the source.
- Never run generated code outside the loop's sandbox before reading it.
- Report plainly: what was checked by a program, what only by votes, and what you verified yourself.

## Limits
- Checks run without network, cards or home folder, at most 60 s (`--check-sec`) and 4 GB. Tools installed under the home folder are not visible; use system programs, or `--check-dir DIR` for more readable folders.
- A harness whose shell blocks localhost or bubblewrap must run the command in a normal terminal.
- One run per folder. Two loops at once share the ten slots: give each fewer `--lanes`.
- Tests of this skill, without cards: `python3 -B $HOME/.agents/skills/nano-loop/tests/test_nano_loop.py` and `test_flow.py` beside it

## Local Nano workers

Use `nano-fast` for 1–4 fast or very long chats and `nano-swarm` for 5–10 parallel chats. Keep Q8 as the default. Choose Turbo only on request. Check `nano-delegate --status` first. All profiles share port 8137. Leave another user’s server alone. For Fast use `nano-delegate --profile fast`, `pi-nano --profile fast` or `pi-swarm --profile fast`. For Fast Turbo use `--profile fast-turbo`. For the ten-slot server keep the original commands, adding `--turbo` for Turbo. See the [Nano operating guide](/srv/dev-bulk/builds/m5n/SWARM.md).

<!-- nano-bug-hunt:begin -->
### Nano for code review

Use Mistral 5 Nano for substantive bug hunts. In the owner’s [Bug Hunt Bench results]($HOME/.agents/skills/nano-swarm/BUG-HUNT.md), Nano high fixed 42.0 of 105 planted bugs and 81.4 unplanted bugs. Max reached 44.3 and 81.7, close to twice the time and API cost. Favor high effort where the interface offers it. These are external results. Give local workers distinct source-backed checks and verify their findings. DeepSeek V4.1 Flash 1214 is a strong independent reviewer for difficult cases. Follow the current project’s routing and GPU rules.
<!-- nano-bug-hunt:end -->

The `nano-loop` command itself uses its dedicated ten-slot Turbo backend. Use the Fast commands above for smaller direct batches.
