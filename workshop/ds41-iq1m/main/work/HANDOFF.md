
## 01:41 coordinator: before a possible restart
Cause: card 0 (<pci-0c>) hangs since 01:38:46, hy41 flow roles2; gpuq_noreset blocked the full reset; queue closed by CARD GUARD.
After the restart: 1. gpuq status, three cards, faultguard status. 2. start the six service lanes (engine.LANE, command in loop.sh start()), then main/work/overnight/after-crash.sh (brings the Neon lanes back to their loop and runs loop.sh). 3. watch-results.sh. 4. Best values: mega6 12.35 / 33.85 ms at 1,200 exact; prefill 405 tok/s; next: clmega EXACT at 16 with the mega6 selection, merge into overnight/staging, new trace, mega7 with flow's second queue.
