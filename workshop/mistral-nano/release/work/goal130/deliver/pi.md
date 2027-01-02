### Final live Pi test on default Q8

One 175 W GPUQ reservation, `d6b3b35d413940458017dbcbe5e29861`, loaded the selected `n32sparse` engine and the normal swarm settings. The test explicitly restored the shared benchmark checkpoint onto ten private slots. Disk session retention was disabled for the fixture. The real Pi clients used a synchronized start and a 256-token cap on both prose turns. The clock for each chat is its own decode time, excluding reads. No separate Turbo Pi run was made.

| Pi cohort | Median | Slowest | Visible median | Visible chats | Tokens/round | Median read | Minimum cached | Common request overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Turn 1 | 89.64 | 88.40 | 14.93 | 8/10 | 1.521 | 27.25 ms | 249984 | 2917 ms |
| Turn 2, ten-chat retry | 85.02 | 81.68 | **0.00** | **0/10** | 1.416 | **91.55 ms** | 249984 | 3898 ms |

All ten second answers were still reasoning at token 256. The 91.548 ms cached read median passes the 180 ms requirement. The slowest read took 262.876 ms after the interleaving test. The separate retrieval question returned all three facts in visible prose on every lane, with 366 generated tokens apiece. A fresh 32,857-token read in the tenth slot overlapped all nine other chats for 4.599 s. Its prefill slices took 30.621 s total, about 1,073 input tokens/s. The request took 33.672 s from pipe submission through the answer. Telemetry recorded 1,611 samples with 28.351 GiB peak, 78/67 °C junction/HBM, zero pauses, UE, DE and release errors.

**The original coordinator exited 1.** Pi reports a capped completion as status 1. It also omitted the two reasoning-only assistant messages when preparing the next turn. Clients 6 and 7 received HTTP 400 for adjacent user messages. The resulting eight-chat attempt is excluded. The CPU test driver waited while the same server completed its read and accepted a full retry from the saved Turn 1 sessions. No GPU process was suspended. The original controller's elapsed time includes that wait. Use the measured pipe interval for the read.

An empty visible assistant turn repaired both histories without copying hidden reasoning. All ten resubmissions were real Pi requests with 250,029–250,121 prompt tokens. No partial batches were combined. Commit `c5cefe5c` additionally checks the model, provider and both neighboring user messages, and labels partial text from explicitly capped replies in the Pi coordinator. These final guards and coordinator formatting were tested offline against the installed provider and preserved session branches. The live retry used the initial repair. The installed copies of `nano-budget.js` and `nano-swarm.ts` match the commit.

To check the original logs, run from `release/work/goal130`. Retain the failed attempt in the evidence. The two scored cohorts begin at records 1 and 39.

```sh
python3 -IB checks/live/check.py live/final.log live/final.jsonl live/retry.log
python3 -B ../../src/tools/m5n/swarm_score.py live/final.log --metrics --first 1
python3 -B ../../src/tools/m5n/swarm_score.py live/final.log --metrics --first 39
```

See `checks/live/AUDIT.md`, `deliver/live-check.log`, `deliver/live.sha256`, `live/captured/` and `deliver/replay-final.log`. The current local driver recognizes the exact CLI limit message and still checks actual lengths and finish reasons in server metrics. A server or client error fails the check.

