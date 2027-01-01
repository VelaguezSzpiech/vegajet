# Q8 joint measurements

MEASURED. One shared document. Each cell gives prose, code and edits. The first of 256 visible tokens is excluded. Each run takes the median across chats and then both orders are combined by median. Separate control noise runs are excluded. † marks an arm with a cooling pause, which can include prompt processing.

Kernel speed is 255 divided by the recorded verification, drafting and commit seconds together. Wall speed also includes host work and cooling after the first token. The hardware guard remained enabled for both clocks. Four chats at 1M use a shared document and private 1,024-position tails for this test only.

## Median visible tokens per second

| C | Arm | 8K kernel | 8K wall | 1M kernel | 1M wall |
| --- | --- | --- | --- | --- | --- |
| 1 | raw | 132.3 / 132.3 / 132.0 | 132.2 / 132.3 / 132.0 | 123.9 / 123.7 / 123.6 | 123.9 / 123.6 / 123.6 |
| 1 | copy | 174.7 / 222.8 / 252.3 | 174.5 / 222.6 / 251.9 | 167.0 / 201.9 / 246.5 | 165.4 / 199.6 / 238.9 |
| 1 | merge | 177.5 / 226.8 / 257.6 | 177.4 / 226.6 / 257.3 | 167.7 / 205.9 / 253.7 | 165.9 / 204.0 / 247.7 |
| 1 | burst | 177.4 / 226.1 / 247.0 | 177.3 / 225.9 / 246.6 | 168.8 / 206.2 / 253.1 | 167.3 / 203.9 / 249.6 |
| 2 | raw | 123.0 / 122.1 / 123.2 | 122.9 / 122.1 / 123.2 | 112.0 / 111.0 / 112.2 | 111.9 / 110.9 / 112.1 |
| 2 | copy | 149.1 / 185.1 / 207.2 | 148.9 / 184.9 / 207.0 | 137.6 / 165.8 / 188.4 | 134.0 / 156.3 / 175.7 |
| 2 | merge | — / — / — | — / — / — | — / — / — | — / — / — |
| 2 | burst | 153.0 / 188.2 / 209.9 | 152.8 / 188.0 / 209.2 | 140.7 / 170.3 / 190.8 | 134.4 / 162.3 / 180.6 |
| 4 | raw | 105.6 / 104.2 / 106.8 | 105.5 / 104.1 / 106.7 | 96.2 / 95.7 / 97.7 | 96.2 / 95.7 / 97.6 |
| 4 | copy | 119.7 / 143.7 / 159.4 | 119.5 / 143.5 / 159.2 | 108.8 / 126.4 / 140.7 | 99.7 / 115.8 / 130.4 |
| 4 | merge | — / — / — | — / — / — | — / — / — | — / — / — |
| 4 | burst | 119.8 / 145.0 / 162.4 | 119.5 / 144.8 / 162.2 | 110.7 / 126.3 / 139.0 | 103.6 / 116.3 / 128.3 |

## Slowest measured chat visible tokens per second

| C | Arm | 8K kernel | 8K wall | 1M kernel | 1M wall |
| --- | --- | --- | --- | --- | --- |
| 1 | raw | 132.3 / 132.3 / 132.0 | 132.2 / 132.3 / 132.0 | 123.9 / 123.7 / 123.6 | 123.9 / 123.6 / 123.6 |
| 1 | copy | 174.6 / 222.0 / 251.8 | 174.4 / 221.8 / 251.3 | 166.8 / 200.9 / 246.4 | 165.3 / 198.4 / 234.6 |
| 1 | merge | 177.5 / 225.3 / 256.9 | 177.3 / 225.1 / 256.7 | 166.4 / 205.1 / 253.1 | 164.4 / 203.3 / 244.8 |
| 1 | burst | 177.2 / 225.6 / 245.9 | 177.1 / 225.4 / 245.4 | 168.7 / 205.5 / 251.2 | 167.1 / 203.3 / 247.2 |
| 2 | raw | 123.0 / 122.1 / 123.2 | 122.9 / 122.1 / 123.2 | 112.0 / 111.0 / 112.2 | 111.9 / 110.9 / 112.1 |
| 2 | copy | 145.2 / 183.1 / 206.2 | 145.0 / 182.9 / 206.0 | 135.0 / 158.1 / 185.9 | 131.5 / 151.1 / 172.8 |
| 2 | merge | — / — / — | — / — / — | — / — / — | — / — / — |
| 2 | burst | 149.0 / 187.2 / 206.6 | 148.8 / 187.0 / 205.6 | 137.5 / 163.5 / 188.3 | 131.0 / 155.3 / 177.0 |
| 4 | raw | 105.6 / 104.2 / 106.8 | 105.5 / 104.1 / 106.7 | 96.2 / 95.7 / 97.7 | 96.2 / 95.7 / 97.6 |
| 4 | copy | 115.3 / 140.2 / 147.6 | 115.1 / 140.0 / 147.4 | 106.4 / 121.3 / 125.5 | 97.3 / 110.1 / 117.0 |
| 4 | merge | — / — / — | — / — / — | — / — / — | — / — / — |
| 4 | burst | 115.3 / 141.4 / 146.2 | 115.0 / 141.2 / 146.0 | 107.5 / 120.6 / 125.2 | 99.7 / 111.5 / 114.1 |

## Actual verification depths

These are per-chat counts for the proposals actually sent to verification. They include suffix continuations. Extended single-chat bursts can verify up to 12 proposals together. The separate [neural depth report](Depth.md) gives K0 through K7 before allocation.

| Prefix | C | Arm | K0 · 1 · 2 · 3 · 4 · 5 · 6 · 7 · 8 · 9 · 10 · 11 · 12 |
| --- | --- | --- | --- |
| 8192 | 1 | burst | 33 · 327 · 199 · 146 · 14 · 16 · 14 · 0 · 0 · 0 · 0 · 2 · 2 |
| 8192 | 1 | copy | 37 · 306 · 221 · 124 · 28 · 34 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 8192 | 1 | merge | 34 · 316 · 212 · 142 · 14 · 34 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 8192 | 2 | burst | 31 · 626 · 566 · 241 · 0 · 65 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 8192 | 2 | copy | 25 · 615 · 573 · 246 · 0 · 66 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 8192 | 4 | burst | 359 · 1553 · 943 · 232 · 7 · 126 · 2 · 0 · 0 · 0 · 0 · 0 · 0 |
| 8192 | 4 | copy | 286 · 1654 · 921 · 232 · 3 · 131 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 1047552 | 1 | burst | 40 · 274 · 260 · 67 · 41 · 32 · 8 · 0 · 0 · 0 · 0 · 0 · 2 |
| 1047552 | 1 | copy | 47 · 261 · 258 · 66 · 47 · 45 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 1047552 | 1 | merge | 45 · 257 · 274 · 67 · 40 · 44 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 1047552 | 2 | burst | 117 · 597 · 521 · 205 · 0 · 70 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 1047552 | 2 | copy | 126 · 572 · 524 · 219 · 0 · 70 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |
| 1047552 | 4 | burst | 572 · 1377 · 817 · 300 · 4 · 129 · 2 · 0 · 0 · 0 · 0 · 0 · 0 |
| 1047552 | 4 | copy | 536 · 1301 · 896 · 296 · 5 · 132 · 0 · 0 · 0 · 0 · 0 · 0 · 0 |

[All timings by chat](Clocks.csv) · [Kernels by width](MRI.md) · [Draft comparisons, quality, recall and required tokens per round](MEASURED.md) · [Acceptance by task](Rates.md)

