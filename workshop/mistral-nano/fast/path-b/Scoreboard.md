# Track 1 single-load Q8 comparison

MEASURED. One shared document. Raw means the new Q8 verifier without drafts. Each cell gives prose, code and edits. The first of 256 visible tokens is excluded. Each run takes the median across chats and then both orders are combined by median. Separate control noise runs are excluded. † marks an arm with a cooling pause, which can include prompt processing.

Kernel speed is 255 divided by the recorded verification, drafting and commit seconds together. Wall speed also includes host work and cooling after the first token. The hardware guard remained enabled for both clocks. Long runs use two or fewer private 1M copies or four private 250K copies.

## Median visible tokens per second

| C | Arm | 8K kernel | 8K wall | Long kernel | Long wall |
| --- | --- | --- | --- | --- | --- |
| 1 | raw | 150.0 / 150.1 / 149.2 | 150.0 / 150.1 / 149.1 | 139.0 / 138.6 / 138.9 | 138.9 / 138.6 / 138.9 |
| 1 | fast | 182.0 / 233.9 / 272.6 | 181.8 / 233.7 / 272.4 | 176.6 / 214.9 / 271.3 | 174.7 / 212.1 / 266.6 |
| 1 | pathb | 187.6 / 237.4 / 281.9 | 187.4 / 237.2 / 281.7 | 182.5 / 221.0 / 288.2 | 180.4 / 217.6 / 283.4 |
| 2 | raw | 130.4 / 129.9 / 131.5 | 130.3 / 129.9 / 131.5 | 120.8 / 117.7 / 120.8 | 120.8 / 117.7 / 120.8 |
| 2 | fast | 157.7 / 198.0 / 222.1 | 157.6 / 197.2 / 221.9 | 146.4 / 177.2 / 200.4 | 144.3 / 171.4 / 196.0 |
| 2 | pathb | 162.6 / 199.8 / 226.9 | 162.4 / 198.9 / 226.7 | 152.2 / 184.6 / 220.6 | 149.7 / 180.1 / 214.3 |
| 4 | raw | 112.6 / 111.6 / 113.8 | 112.6 / 111.6 / 113.7 | 104.4 / 102.7 / 105.1 | 104.4 / 102.6 / 105.0 |
| 4 | fast | 125.1 / 148.2 / 167.0 | 124.9 / 148.0 / 166.9 | 115.6 / 138.9 / 146.8 | 114.8 / 138.0 / 145.9 |
| 4 | pathb | 128.6 / 150.0 / 165.3 | 128.4 / 149.8 / 165.1 | 117.8 / 141.4 / 152.7 | 117.1 / 140.3 / 151.5 |

## Slowest measured chat visible tokens per second

| C | Arm | 8K kernel | 8K wall | Long kernel | Long wall |
| --- | --- | --- | --- | --- | --- |
| 1 | raw | 150.0 / 150.1 / 149.2 | 150.0 / 150.1 / 149.1 | 139.0 / 138.6 / 138.9 | 138.9 / 138.6 / 138.9 |
| 1 | fast | 181.5 / 231.8 / 271.9 | 181.4 / 231.6 / 271.6 | 175.4 / 214.7 / 271.3 | 173.6 / 211.9 / 266.4 |
| 1 | pathb | 187.3 / 237.0 / 281.8 | 187.2 / 236.9 / 281.5 | 182.0 / 220.1 / 288.1 | 179.9 / 216.3 / 283.3 |
| 2 | raw | 130.4 / 129.9 / 131.5 | 130.3 / 129.8 / 131.5 | 120.8 / 117.7 / 120.8 | 120.8 / 117.7 / 120.7 |
| 2 | fast | 155.8 / 194.4 / 214.8 | 155.6 / 193.3 / 214.5 | 143.8 / 173.6 / 198.4 | 141.7 / 166.0 / 193.9 |
| 2 | pathb | 160.8 / 196.3 / 220.5 | 160.6 / 194.7 / 220.3 | 148.0 / 178.3 / 219.5 | 145.7 / 174.2 / 213.2 |
| 4 | raw | 112.6 / 111.6 / 113.8 | 112.6 / 111.6 / 113.7 | 104.4 / 102.7 / 105.1 | 104.4 / 102.6 / 105.0 |
| 4 | fast | 122.4 / 145.3 / 154.5 | 122.2 / 145.1 / 154.3 | 109.8 / 132.3 / 128.4 | 109.2 / 131.4 / 127.7 |
| 4 | pathb | 124.4 / 147.2 / 152.1 | 124.3 / 147.0 / 151.9 | 112.0 / 135.7 / 132.2 | 111.3 / 134.6 / 131.3 |

## Actual verification depths

These are per-chat counts for the proposals actually sent to verification. They include suffix continuations. The selected policy uses short bursts. The separate [neural depth report](Depth.md) gives K0 through K7 before allocation.

| Prefix | C | Arm | K0 · 1 · 2 · 3 · 4 · 5 · 6 · 7 · 8 · 9 · 10 · 11 · 12 |
| --- | --- | --- | --- |
| 8192 | 1 | fast | 57 · 276 · 188 · 202 · 2 · 38 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 8192 | 1 | pathb | 36 · 398 · 96 · 204 · 2 · 38 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 8192 | 2 | fast | 27 · 581 · 624 · 234 · 0 · 64 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 8192 | 2 | pathb | 17 · 560 · 711 · 184 · 0 · 66 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 8192 | 4 | fast | 144 · 1810 · 943 · 182 · 3 · 131 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 8192 | 4 | pathb | 186 · 1912 · 838 · 175 · 3 · 135 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 249984 | 4 | fast | 453 · 1482 · 926 · 238 · 8 · 115 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 249984 | 4 | pathb | 504 · 1480 · 913 · 218 · 5 · 119 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 1047552 | 1 | fast | 67 · 200 · 332 · 56 · 36 · 41 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 1047552 | 1 | pathb | 44 · 231 · 289 · 97 · 28 · 40 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 1047552 | 2 | fast | 76 · 654 · 530 · 185 · 0 · 72 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 1047552 | 2 | pathb | 57 · 556 · 576 · 220 · 0 · 70 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |

[All timings by chat](Clocks.csv) · [Kernels by width](MRI.md) · [Draft comparisons, quality, recall and required tokens per round](MEASURED.md) · [Acceptance by task](Rates.md)

