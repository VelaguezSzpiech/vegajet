# Nano fast · controls · M 24 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 24.0578 ms, submit through join 23.8115 ms.
DERIVED scaling factor 0.945515 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| recur lanes large | 2986.66 | 0.00 | 2986.66 |
| stage1 routing | 2594.38 | 0.00 | 2594.38 |
| row mix | 2573.28 | 0.00 | 2573.28 |
| expert down | 3775.90 | 1790.87 | 1985.02 |
| combined projections | 2617.30 | 714.81 | 1902.49 |
| ffn up | 1565.28 | 204.53 | 1360.75 |
| collapse | 787.08 | 0.00 | 787.08 |
| expert up | 1908.28 | 1272.12 | 636.15 |
| full chunk | 596.32 | 0.00 | 596.32 |
| index | 417.69 | 0.00 | 417.69 |
| tile2d | 376.92 | 0.00 | 376.92 |
| open projections | 608.95 | 279.17 | 329.78 |
| latent down | 499.38 | 172.30 | 327.08 |
| vocabulary | 599.53 | 330.91 | 268.62 |
| stage2 expert up | 779.75 | 518.75 | 261.00 |
| host | 246.36 | 0.00 | 246.36 |
| norm3072 | 214.86 | 0.00 | 214.86 |
| attention output | 291.67 | 108.57 | 183.10 |
| ep | 141.37 | 0.00 | 141.37 |
| ffn down | 180.44 | 62.04 | 118.40 |
| attention | 88.65 | 0.00 | 88.65 |
| index projection | 94.14 | 15.51 | 78.63 |
| embedding open | 77.68 | 0.00 | 77.68 |
| group | 35.97 | 0.00 | 35.97 |
