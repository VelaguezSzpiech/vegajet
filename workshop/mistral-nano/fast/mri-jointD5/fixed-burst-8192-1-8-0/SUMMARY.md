# Nano fast · jointD5 · M 8 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 12.2867 ms, submit through join 12.0875 ms.
DERIVED scaling factor 0.916469 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 1315.28 | 0.00 | 1315.28 |
| stage1 routing | 1103.07 | 0.00 | 1103.07 |
| recur lanes large | 1017.99 | 0.00 | 1017.99 |
| ffn up | 932.97 | 204.53 | 728.43 |
| combined projections | 1438.62 | 714.81 | 723.81 |
| expert down | 1498.16 | 895.73 | 602.42 |
| collapse | 442.32 | 0.00 | 442.32 |
| tile2d | 371.33 | 0.00 | 371.33 |
| full chunk | 292.72 | 0.00 | 292.72 |
| index | 245.38 | 0.00 | 245.38 |
| expert up | 880.70 | 637.23 | 243.47 |
| norm3072 | 221.64 | 0.00 | 221.64 |
| host | 199.25 | 0.00 | 199.25 |
| latent down | 369.18 | 171.94 | 197.24 |
| open projections | 475.23 | 279.17 | 196.06 |
| attention output | 251.99 | 108.57 | 143.42 |
| ep | 129.14 | 0.00 | 129.14 |
| stage2 expert up | 368.75 | 258.51 | 110.24 |
| vocabulary | 428.50 | 330.91 | 97.59 |
| index projection | 86.27 | 15.51 | 70.76 |
| ffn down | 126.52 | 62.04 | 64.48 |
| attention | 59.61 | 0.00 | 59.61 |
| embedding open | 32.08 | 0.00 | 32.08 |
