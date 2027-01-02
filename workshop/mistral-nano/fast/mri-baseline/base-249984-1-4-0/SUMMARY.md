# Nano fast · baseline · M 4 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 10.4449 ms, submit through join 10.1495 ms.
DERIVED scaling factor 0.893516 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| combined projections | 2408.24 | 1166.53 | 1241.71 |
| exchange mix | 935.80 | 0.00 | 935.80 |
| stage1 routing | 684.36 | 0.00 | 684.36 |
| ffn up | 798.95 | 143.34 | 655.60 |
| recur lanes large | 618.56 | 0.00 | 618.56 |
| index | 547.19 | 0.00 | 547.19 |
| attention | 468.52 | 0.00 | 468.52 |
| expert up | 829.11 | 405.17 | 423.94 |
| expert down | 983.69 | 560.85 | 422.84 |
| collapse | 311.98 | 0.00 | 311.98 |
| host | 295.44 | 0.00 | 295.44 |
| norm3072 | 203.83 | 0.00 | 203.83 |
| open projections | 388.36 | 186.12 | 202.24 |
| ep | 133.74 | 0.00 | 133.74 |
| stage2 expert up | 254.19 | 154.92 | 99.26 |
| attention output | 138.03 | 62.04 | 75.99 |
| vocabulary | 385.71 | 330.91 | 54.80 |
| group | 37.60 | 0.00 | 37.60 |
| embedding open | 21.59 | 0.00 | 21.59 |
