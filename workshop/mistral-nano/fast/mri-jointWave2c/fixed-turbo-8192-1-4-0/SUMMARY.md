# Nano fast · jointWave2c · M 4 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 9.1510 ms, submit through join 8.9730 ms.
DERIVED scaling factor 0.895695 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| row mix i8 | 854.35 | 0.00 | 854.35 |
| ffn up | 942.10 | 205.38 | 736.72 |
| combined projections | 1212.93 | 714.81 | 498.11 |
| attention | 461.14 | 0.00 | 461.14 |
| collapse | 438.58 | 0.00 | 438.58 |
| expert down | 943.33 | 543.28 | 400.05 |
| stage1 routing | 390.98 | 0.00 | 390.98 |
| recur lanes large | 366.28 | 0.00 | 366.28 |
| tile2d | 310.19 | 0.00 | 310.19 |
| index | 215.46 | 0.00 | 215.46 |
| norm3072 | 214.52 | 0.00 | 214.52 |
| expert up | 595.10 | 387.84 | 207.26 |
| host | 177.96 | 0.00 | 177.96 |
| open projections | 453.89 | 279.17 | 174.72 |
| latent down | 334.51 | 172.79 | 161.72 |
| attention output | 243.44 | 108.57 | 134.87 |
| ep | 124.98 | 0.00 | 124.98 |
| stage2 expert up | 254.69 | 155.44 | 99.25 |
| index projection | 86.95 | 15.51 | 71.44 |
| ffn down | 123.34 | 62.04 | 61.30 |
| vocabulary | 385.65 | 330.91 | 54.74 |
| embedding open | 20.58 | 0.00 | 20.58 |
