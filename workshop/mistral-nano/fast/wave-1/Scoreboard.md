# Q8 joint measurements

MEASURED. One shared document. Each cell gives prose, code and edits. The first of 256 visible tokens is excluded. Each run takes the median across chats and then both orders are combined by median. Separate control noise runs are excluded. † marks an arm with a cooling pause, which can include prompt processing.

Kernel speed is 255 divided by the recorded verification, drafting and commit seconds together. Wall speed also includes host work and cooling after the first token. The hardware guard remained enabled for both clocks. Long runs use two or fewer private 1M copies or four private 250K copies.

## Median visible tokens per second

| C | Arm | 8K kernel | 8K wall | Long kernel | Long wall |
| --- | --- | --- | --- | --- | --- |
| 1 | raw | 131.7 / 131.1 / 131.9 | 131.7 / 131.0 / 131.9 | 123.5 / 123.7 / 123.7 | 123.5 / 123.7 / 123.7 |
| 1 | copy | 174.1 / 222.8 / 252.2 | 174.0 / 222.7 / 252.0 | 165.0 / 203.7 / 248.1 | 162.2 / 200.8 / 244.9 |
| 1 | fast | 182.4 / 232.5 / 274.0 | 182.2 / 232.4 / 273.8 | 175.3 / 214.8 / 268.4 | 173.7 / 210.5 / 264.7 |
| 2 | raw | 123.1 / 121.8 / 123.4 | 123.1 / 121.7 / 123.3 | 113.3 / 111.9 / 113.5 | 113.2 / 111.9 / 113.5 |
| 2 | copy | 148.1 / 182.8 / 206.0 | 148.0 / 182.6 / 205.8 | 136.2 / 166.0 / 187.3 | 132.8 / 160.7 / 184.0 |
| 2 | fast | 157.5 / 199.2 / 222.9 | 157.4 / 199.1 / 222.7 | 144.8 / 179.0 / 201.9 | 140.7 / 174.4 / 197.4 |
| 4 | raw | 105.0 / 104.8 / 106.9 | 105.0 / 104.8 / 106.9 | 98.5 / 96.8 / 99.1 | 98.4 / 96.7 / 99.0 |
| 4 | copy | 118.6 / 144.3 / 161.8 | 118.5 / 143.9 / 161.6 | 111.6 / 132.8 / 142.3 | 111.1 / 132.0 / 141.3 |
| 4 | fast | 126.4 / 148.5 / 165.6 | 126.2 / 148.3 / 165.3 | 116.3 / 137.3 / 147.2 | 115.7 / 136.4 / 146.2 |

## Slowest measured chat visible tokens per second

| C | Arm | 8K kernel | 8K wall | Long kernel | Long wall |
| --- | --- | --- | --- | --- | --- |
| 1 | raw | 131.7 / 131.1 / 131.9 | 131.7 / 131.0 / 131.9 | 123.5 / 123.7 / 123.7 | 123.5 / 123.7 / 123.7 |
| 1 | copy | 174.1 / 222.7 / 251.2 | 173.9 / 222.6 / 251.0 | 164.7 / 203.5 / 245.7 | 161.8 / 199.5 / 241.9 |
| 1 | fast | 181.9 / 232.5 / 273.8 | 181.6 / 232.3 / 273.6 | 174.7 / 214.8 / 265.1 | 173.3 / 208.8 / 261.5 |
| 2 | raw | 123.1 / 121.8 / 123.4 | 123.1 / 121.7 / 123.3 | 113.3 / 111.9 / 113.5 | 113.2 / 111.9 / 113.5 |
| 2 | copy | 145.2 / 182.7 / 203.3 | 145.1 / 182.6 / 203.0 | 132.2 / 159.6 / 186.1 | 128.0 / 153.3 / 182.9 |
| 2 | fast | 155.5 / 195.6 / 215.3 | 155.4 / 195.4 / 215.1 | 141.4 / 174.6 / 201.0 | 137.8 / 168.4 / 196.4 |
| 4 | raw | 105.0 / 104.8 / 106.9 | 104.9 / 104.8 / 106.9 | 98.5 / 96.8 / 99.1 | 98.4 / 96.7 / 99.0 |
| 4 | copy | 114.8 / 139.3 / 145.5 | 114.6 / 139.0 / 145.3 | 104.8 / 127.4 / 124.6 | 104.3 / 126.5 / 123.7 |
| 4 | fast | 122.9 / 144.8 / 152.7 | 122.8 / 144.6 / 152.4 | 109.6 / 133.6 / 128.5 | 109.0 / 132.7 / 127.6 |

## Actual verification depths

These are per-chat counts for the proposals actually sent to verification. They include suffix continuations. The selected policy uses short bursts. The separate [neural depth report](Depth.md) gives K0 through K7 before allocation.

| Prefix | C | Arm | K0 · 1 · 2 · 3 · 4 · 5 · 6 · 7 · 8 · 9 · 10 · 11 · 12 |
| --- | --- | --- | --- |
| 8192 | 1 | copy | 35 · 318 · 212 · 134 · 20 · 34 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 8192 | 1 | fast | 58 · 309 · 148 · 214 · 2 · 38 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 8192 | 2 | copy | 30 · 717 · 491 · 238 · 0 · 64 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 8192 | 2 | fast | 28 · 588 · 610 · 242 · 0 · 64 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 8192 | 4 | copy | 366 · 1474 · 1025 · 225 · 0 · 134 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 8192 | 4 | fast | 168 · 1791 · 949 · 173 · 2 · 132 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 249984 | 4 | copy | 507 · 1289 · 986 · 298 · 5 · 117 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 249984 | 4 | fast | 472 · 1489 · 902 · 251 · 6 · 116 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 1047552 | 1 | copy | 46 · 265 · 261 · 68 · 42 · 45 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 1047552 | 1 | fast | 65 · 256 · 284 · 62 · 32 · 42 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 1047552 | 2 | copy | 154 · 613 · 481 · 208 · 0 · 72 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 1047552 | 2 | fast | 83 · 596 · 587 · 176 · 0 · 72 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |

[All timings by chat](Clocks.csv) · [Kernels by width](MRI.md) · [Draft comparisons, quality, recall and required tokens per round](MEASURED.md) · [Acceptance by task](Rates.md)

