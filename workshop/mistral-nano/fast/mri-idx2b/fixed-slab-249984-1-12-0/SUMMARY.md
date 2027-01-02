# Nano fast · idx2b · M 12 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 15.9750 ms, submit through join 15.7505 ms.
DERIVED scaling factor 0.912706 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| row mix | 1540.94 | 0.00 | 1540.94 |
| recur lanes large | 1526.96 | 0.00 | 1526.96 |
| stage1 routing | 1409.04 | 0.00 | 1409.04 |
| ffn up | 1209.77 | 204.53 | 1005.24 |
| index | 953.67 | 0.00 | 953.67 |
| combined projections | 1647.76 | 714.81 | 932.95 |
| expert down | 2080.53 | 1241.02 | 839.51 |
| collapse | 568.32 | 0.00 | 568.32 |
| tile2d | 384.54 | 0.00 | 384.54 |
| full chunk | 380.78 | 0.00 | 380.78 |
| expert up | 1159.65 | 880.54 | 279.11 |
| latent down | 445.44 | 172.55 | 272.89 |
| open projections | 520.83 | 279.17 | 241.65 |
| host | 224.49 | 0.00 | 224.49 |
| norm3072 | 204.81 | 0.00 | 204.81 |
| attention output | 263.11 | 108.57 | 154.55 |
| vocabulary | 464.93 | 330.91 | 134.02 |
| ep | 133.51 | 0.00 | 133.51 |
| stage2 expert up | 485.30 | 360.49 | 124.82 |
| ffn down | 137.56 | 62.04 | 75.52 |
| index projection | 87.33 | 15.51 | 71.82 |
| attention | 65.06 | 0.00 | 65.06 |
| embedding open | 43.74 | 0.00 | 43.74 |
| group | 36.95 | 0.00 | 36.95 |
