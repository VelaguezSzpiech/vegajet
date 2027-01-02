# Running a Gemini Neon kernel lane

## Folder
One folder per lane holding `brief.md`, the climb flow `flow/`, and the lane's source tree. The lane ends when `DONE` or `STOP` exists there.

## Brief template (`brief.md`, at most 250 words)
Neon reads this every round, so it carries only what Neon cannot find by itself.

    Goal: make <kernel> faster. Now <measured ms in the whole step>, floor <ms>, target <ms>. It matters because <what the step is for>.
    Files you own: <paths>. Base commit: <hash>.
    Read: <profile file>, the matching lines of <DEAD_ENDS.md>, <hardware notes>.
    Each round: several switch-guarded variants, CPU bit check on each, simulator to drop clear losers,
    then `climb.py try flow "SW_A=1" "SW_B=1" --why "..."`. `climb.py status flow` says where you are.
    <Card access: "you may submit through the score program" or "hand candidates to the integrator".>
    Done when: <target> is measured and bits are equal; then write DONE. If you can show it is out of reach,
    write the lower bound and its arithmetic to REPORT.md and write STOP.

A lane gets card access only if the project's current orders say so.

## Start it
Stop any older Neon runner first. The first command is preferred; the others take over, in order, while a quota is out.
`-p` takes the prompt as its value, so it goes last.

```bash
python3 $HOME/.agents/skills/hillclimb/scripts/supervise.py add neon-kernel --cwd DIR \
  --cmd 'agy --model gemini-4-neon-high --mode auto --no-server --add-dir "$PWD" -p "$(cat brief.md; python3 $HOME/.agents/skills/hillclimb/scripts/climb.py status flow)" </dev/null' \
  --cmd 'pi -p --no-session --model opencode-go/deepseek-v4.1-flash --thinking high "$(cat brief.md; python3 $HOME/.agents/skills/hillclimb/scripts/climb.py status flow)" </dev/null' \
  --cmd 'cd "$PWD" && $HOME/.opencode/bin/opencode run --auto --standalone -m opencode-go/deepseek-v4.1-flash "$(cat brief.md; python3 $HOME/.agents/skills/hillclimb/scripts/climb.py status flow)" </dev/null' \
  --cmd 'cd "$PWD" && $HOME/.opencode/bin/opencode run --auto --standalone -m opencode/deepseek-v4.1-flash-free "$(cat brief.md; python3 $HOME/.agents/skills/hillclimb/scripts/climb.py status flow)" </dev/null'
```

These commands have not yet run under the supervisor. After adding the lane, check `supervise.py list` and the first round log in `$HOME/.local/state/climb/`.
