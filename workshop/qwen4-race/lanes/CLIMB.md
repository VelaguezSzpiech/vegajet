# Hill climbing (owner, 2026-12-26): autonomous, fast, until the goal speed is reached
Score: ms per step at 30 chats (second: 16 chats). Now 20.9 at 118K. Goal 14.3 (70 tok/s per chat), then 10 (100 tok/s).
OWNER, 2026-12-26 11:20: TWO lanes only. attn, xchg and draft are paused.
| Lane | Owns | now ms | weight-read floor ms |
|---|---|---|---|
| mix | mixers 2.95 (down 80 + up 80 launches), router with plan 1.05 | 4.00 | 0.26 |
| moe | dense products: linear in 1.44, linear out 0.90, full in 0.80, full out 0.29; experts up 2.84, down 1.99 | 8.26 | 0.65 dense, 3.1 to 3.5 experts |
Closed by the owner: coarse block scan, stride, sharing selections. Linear state stays as it is.
One climb, over and over:
1. Take the largest gap you own. Write one hypothesis with a number (ms per step).
2. Cheapest test that can kill it: arithmetic on the csv, then the simulator, old against new. Kill it fast: 15 minutes without a sign of gain is enough.
3. Build it. CPU check equal, gate passed. Try variants (tiles, waves, unrolling, layout) with a script over the simulator, not by hand.
4. Whole model: `lanes/ab.sh LANE "SWITCH=1" "what this decides"` (short text, about 3 minutes on the cards; add `long` only for full attention). It writes SCORES.tsv. Bundle several switches of yours if each has its own CPU proof.
5. Better and same bits: KEEP, commit "KEEP old -> new ms". Not better: revert the code and write one line into DEAD_ENDS.md with the number and the cause. An unchanged measurement is a result too.
6. One line in work/CLIMB.tsv: time, hypothesis, forecast, measured, KEEP or REVERT. Go to 1 at once.
Rules: a gain under 0.35 ms at 30 chats is not worth a card run alone, bundle it. Three reverts in a row on one part: another structure, not another setting. Start every round with `git merge qwen4/swarm-attn` and solve conflicts in your files. While a card run waits in the queue, work on the next hypothesis.
A round ends after each KEEP, or after about an hour. STATUS: KEEP what (coordinator merges, your next round starts by itself), CONTINUE, or BLOCKED reason (only if nothing at all is possible). Never "done" while the target is not reached; if you believe it cannot be reached, write the lower bound with its arithmetic into REPORT.md and attack the assumption behind it.
