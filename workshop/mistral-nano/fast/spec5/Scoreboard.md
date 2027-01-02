# Track 5 • DROP

MEASURED on Card 0. Native MTP output rows only. 18 train / 9 eval captures from three distinct English prompt groups, plus eight matched adapter traces. Context and formatting variants repeat questions. This split measures a narrow workload.
FP16 warm-start took 31.23 seconds including startup for 606 updates. Physical peak 0.875 GiB. Zero nonfinite values. Updated 772 frequent rows, 763 after Q8 rounding. No production weights changed.

| Held-out depth | Original matches | Trained matches |
|---|---:|---:|
|1|2406/2988|2394/2988|
|2|1616/2312|1617/2312|
|3|960/1571|954/1571|

## Single resident base → trained → base replay

MEASURED on one Q8 ten-slot process with one or ten active chats at 249,984 positions. C1 here uses the shared ten-slot engine. Production Fast has its own scalar path. The scale was zero for direct prompts, 0.85 for the coding and edit answer checks and both settings for facts.

All speed columns give median visible tokens/s per chat followed by the slowest. The first token is excluded. Percentage change is DERIVED against the arithmetic mean of both controls. The 5% gate requires output equivalence first. Rates on different outputs are diagnostic only.

| Prompt | Control | Trained | Control repeat | Median change | Slowest change | Exact raw IDs in each arm |
|---|---:|---:|---:|---:|---:|---|
| prose1 | 161.7 / 161.7 | 163.2 / 163.2 | 161.9 / 161.9 | +0.88% | +0.88% | no / no / no |
| code1 | 191.7 / 191.7 | 186.7 / 186.7 | 187.4 / 187.4 | -1.52% | -1.52% | no / no / no |
| prose10 | 80.7 / 78.5 | 80.1 / 79.2 | 80.1 / 78.0 | -0.29% | +1.15% | yes / yes / yes |
| code10 | 83.8 / 80.8 | 83.1 / 80.1 | 84.2 / 80.8 | -1.04% | -0.88% | yes / yes / yes |

| Run | C | Whole responses matching raw | Exact raw token positions in those responses | Facts off / on |
|---|---:|---:|---:|---:|
| first | 1 | 0/5 | 0/2001 | 3 of 3 / 3 of 3 |
| first | 10 | 50/50 | 17666/17666 | 30 of 30 / 30 of 30 |
| test | 1 | 0/5 | 0/2001 | 3 of 3 / 3 of 3 |
| test | 10 | 50/50 | 17666/17666 | 30 of 30 / 30 of 30 |
| last | 1 | 0/5 | 0/2001 | 3 of 3 / 3 of 3 |
| last | 10 | 50/50 | 17666/17666 | 30 of 30 / 30 of 30 |

All three full-vocabulary comparisons against the frozen Q8 M10 trace (640 positions) recorded [640, 640, 640] byte-identical rows. Forced logits are a different check from live greedy replay.
Single-lane raw used M1 throughout. The original draft control mixed M1, M2 and M3. Original draft IDs first differed at offsets 10 and 36 on prose and code. Raw C1 with adapter disabled hit 844 tokens with no visible answer. No specific kernel cause can be proved by this run.
Raw control facts C1 off/on [0, 3] / [3, 3], C10 off/on [30, 30] / [30, 30]. TTA cases capped or empty across all arms including raw: 16.
All direct cases 256 visible tokens = True. Eligible for speed comparison = False. Clears throughput gate alone = False. One pass only. Use the original local MTP draft weights.

MEASURED peak 28.444 GiB/card, 74 °C junction, 66 °C HBM, VrMem1 119. Timed pauses 0.0 ms. Pre-turn cooling 95.87 s. RAS zero = True. Hardware checks = True. Queue release 134 ms.

See training.json, qat.log, readout-test.log, decision.json, turns.json, suite.jsonl and health.json for all match counts and complete per-chat evidence.
