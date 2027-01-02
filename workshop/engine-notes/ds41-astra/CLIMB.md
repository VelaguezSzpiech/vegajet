# Hillclimbing (order of the user, 26 Dec 00:50): climb until the goal speeds are reached
| Speed (tok/s) | Now, MEASURED | First step | Goal |
|---|---|---|---|
| Plain, 1,200 / 256K / 1M tokens | 83.0 / 73.1 / 68.4 | 100 to 110 | 150 |
| Prose with drafts | about 88 | 120 | 170 |
Plain decode stays exact, all 384 experts stay, the draft model stays. The goal may be out of reach: then show the bound with numbers, never bend a number.

## Hill = the best proven combination, not staging alone
Staging c687e209 + csarows (clctx, whole model: -1.11 ms per draft pass at 1,200, -2.26 at 1M; rows 2 to 5, six rows only at long context) + dense p8 (branch iq1m/clprefill-dense-model d1fa21af, whole model: -0.98 ms at 1,200; 1M incomplete). gu_deal (clrace3) is only simulated: not in the hill yet.
astra2 merges the first two in its own clone (p8 stored once), tests them together and writes branch, commit, build path and measured ms into HILL.md. After that everybody starts from HILL.md, and whoever has a proven gain merges it there and updates HILL.md.

## Inner climb: CPU and simulator, no cards, no lower limit per step
1. Take the largest block of your area (time minus floor). Write a small generator for its kernel with real choices: data layout, lane split, order of loads, unroll, launch split and fusion, wave count.
2. Loop by script, not by hand: change ONE thing, compile, bits against the reference on real weights, simulator time. Better and exact: keep. Otherwise: back. Log every try in rN/climb.tsv (time, change, us before, us after, bits, kept or not).
3. After 8 tries in a row without gain: no more small changes, start again from a different structure. After two structures without gain: next largest block, also outside your area if nobody in SCORE.tsv has claimed it.
4. Small exact gains are not thrown away: keep them on your branch as a stack. A component below 1 ms goes to the cards when the stack it belongs to, each part with its own proof and CPU check, reaches 1 ms per step.

## Outer climb: cards
One card for bits and time, then the whole model against HILL with the switch off and on in turn, short AND long context. Limits of the gate stay as they are. Only MEASURED whole-model gains move the hill.

## Scoreboard: ../SCORE.tsv, one line per result (append with >>, never change lines of others)
time, lane, block, claim|sim|card|model, us per step before, after, context and rows, bits, commit, log
"claim" = I take this block now. Read it at the start of every round; no two lanes on the same block unless the second has another structure.

## A round
Never end a round with a plan, a question or "no candidate": the next try is always there. While the queue is busy, climb on the CPU. DONE only if the goals are measured in the whole model, or every block is shown to be at its bound. End STATUS with: best measured gain so far, current block, next try.

## Learned from the fast engines (Nano, Qwen4; added 01:17)
- One model load judges many changes: put every CPU-exact change behind its own switch into one build, base and all candidates in turn in one run. Each needs its own proof.
- Gains do not add up: measure the combination again before it becomes the hill.
- Kernel rewrites usually deliver; fusing launches mostly brings a fifth of the forecast. The simulator only rejects and sizes, it is usually too fast.
- Fill output buffers with junk before every timed launch, use inputs you did not tune on, more than one shape.
- Tools: $HOME/.agents/skills/hillclimb/SKILL.md. Do NOT register our lanes in its supervisor: climb.sh runs them already.
