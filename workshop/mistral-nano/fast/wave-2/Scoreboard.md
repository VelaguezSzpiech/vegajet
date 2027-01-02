# Frozen Q8 and INT8 joint measurements

MEASURED. One shared document. Raw means Turbo without drafts. Each cell gives prose, code and edits. The first of 256 visible tokens is excluded. Each run takes the median across chats and then both orders are combined by median. Separate control noise runs are excluded. † marks an arm with a cooling pause, which can include prompt processing.

Kernel speed is 255 divided by the recorded verification, drafting and commit seconds together. Wall speed also includes host work and cooling after the first token. The hardware guard remained enabled for both clocks. Long runs use two or fewer private 1M copies or four private 250K copies.

## Median visible tokens per second

| C | Arm | 8K kernel | 8K wall | Long kernel | Long wall |
| --- | --- | --- | --- | --- | --- |
| 1 | raw | 144.5 / 145.5 / 143.9 | 144.4 / 145.5 / 143.8 | 135.2 / 134.8 / 134.8 | 135.1 / 134.8 / 134.7 |
| 1 | fast | 182.6 / 231.1 / 271.8 | 182.4 / 230.1 / 270.7 | 174.7 / 212.6 / 269.2 | 172.6 / 208.8 / 265.1 |
| 1 | turbo | 174.3 / 238.4 / 269.6 | 174.2 / 238.3 / 269.0 | 174.8 / 202.4 / 263.9 | 172.6 / 200.0 / 260.4 |
| 2 | raw | 124.4 / 122.6 / 124.2 | 124.4 / 122.6 / 124.2 | 114.7 / 113.4 / 114.6 | 114.6 / 113.4 / 114.6 |
| 2 | fast | 155.9 / 196.1 / 220.1 | 155.7 / 196.0 / 219.9 | 146.0 / 177.6 / 201.8 | 143.7 / 173.5 / 196.6 |
| 2 | turbo | 161.5 / 200.4 / 231.2 | 161.2 / 200.2 / 231.0 | 147.2 / 185.0 / 204.8 | 145.0 / 180.8 / 199.4 |
| 4 | raw | 108.9 / 107.9 / 109.2 | 108.9 / 107.9 / 109.1 | 101.0 / 99.8 / 101.4 | 101.0 / 99.8 / 101.3 |
| 4 | fast | 125.4 / 147.4 / 166.7 | 125.3 / 146.9 / 166.5 | 115.6 / 137.4 / 146.5 | 114.9 / 136.5 / 145.4 |
| 4 | turbo | 130.1 / 153.1 / 172.7 | 129.9 / 152.7 / 172.4 | 112.9 / 141.3 / 155.5 | 112.1 / 140.3 / 154.4 |

## Slowest measured chat visible tokens per second

| C | Arm | 8K kernel | 8K wall | Long kernel | Long wall |
| --- | --- | --- | --- | --- | --- |
| 1 | raw | 144.5 / 145.5 / 143.9 | 144.4 / 145.5 / 143.8 | 135.2 / 134.8 / 134.8 | 135.1 / 134.8 / 134.7 |
| 1 | fast | 182.4 / 231.0 / 270.9 | 182.2 / 229.5 / 268.9 | 174.1 / 212.5 / 267.7 | 172.2 / 208.8 / 264.5 |
| 1 | turbo | 174.3 / 238.4 / 269.2 | 174.1 / 238.2 / 268.2 | 174.7 / 200.5 / 263.9 | 172.0 / 198.2 / 259.9 |
| 2 | raw | 124.4 / 122.6 / 124.2 | 124.4 / 122.6 / 124.2 | 114.7 / 113.4 / 114.6 | 114.6 / 113.4 / 114.6 |
| 2 | fast | 154.0 / 192.1 / 218.0 | 153.9 / 191.9 / 217.8 | 142.4 / 173.4 / 200.4 | 140.2 / 168.9 / 195.2 |
| 2 | turbo | 154.5 / 193.8 / 227.4 | 154.2 / 193.6 / 227.1 | 145.9 / 173.4 / 197.0 | 143.8 / 169.3 / 191.4 |
| 4 | raw | 108.9 / 107.9 / 109.2 | 108.9 / 107.9 / 109.1 | 101.0 / 99.8 / 101.4 | 101.0 / 99.8 / 101.3 |
| 4 | fast | 121.5 / 144.0 / 154.1 | 121.4 / 143.3 / 153.9 | 110.4 / 132.4 / 128.1 | 109.6 / 131.6 / 127.3 |
| 4 | turbo | 127.4 / 141.6 / 158.7 | 127.3 / 141.4 / 158.4 | 110.7 / 131.9 / 132.9 | 109.9 / 131.0 / 132.0 |

## Actual verification depths

These are per-chat counts for the proposals actually sent to verification. They include suffix continuations. The selected policy uses short bursts. The separate [neural depth report](Depth.md) gives K0 through K7 before allocation.

| Prefix | C | Arm | K0 · 1 · 2 · 3 · 4 · 5 · 6 · 7 · 8 · 9 · 10 · 11 · 12 |
| --- | --- | --- | --- |
| 8192 | 1 | fast | 57 · 320 · 131 · 218 · 2 · 38 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 8192 | 1 | turbo | 58 · 133 · 307 · 212 · 2 · 38 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 8192 | 2 | fast | 38 · 630 · 554 · 253 · 0 · 64 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 8192 | 2 | turbo | 27 · 499 · 672 · 232 · 0 · 62 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 8192 | 4 | fast | 174 · 1771 · 950 · 184 · 3 · 131 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 8192 | 4 | turbo | 120 · 1760 · 1104 · 106 · 1 · 122 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 249984 | 4 | fast | 452 · 1460 · 939 · 246 · 6 · 117 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 249984 | 4 | turbo | 373 · 1546 · 930 · 233 · 1 · 137 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 1047552 | 1 | fast | 70 · 208 · 325 · 58 · 33 · 42 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 1047552 | 1 | turbo | 56 · 200 · 358 · 54 · 29 · 46 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 1047552 | 2 | fast | 72 · 665 · 521 · 182 · 0 · 72 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 1047552 | 2 | turbo | 60 · 612 · 534 · 199 · 0 · 72 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |

[All timings by chat](Clocks.csv) · [Kernels by width](MRI.md) · [Draft comparisons, quality, recall and required tokens per round](MEASURED.md) · [Acceptance by task](Rates.md)

