# Nano fast · controls · M 16 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 22.5091 ms, submit through join 22.2549 ms.
DERIVED scaling factor 0.938236 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 4727.54 | 0.00 | 4727.54 |
| recur lanes large | 1995.40 | 0.00 | 1995.40 |
| row mix | 1895.31 | 0.00 | 1895.31 |
| stage1 routing | 1791.58 | 0.00 | 1791.58 |
| expert down | 2737.32 | 1433.97 | 1303.35 |
| ffn up | 1339.73 | 204.66 | 1135.07 |
| combined projections | 1803.14 | 714.81 | 1088.32 |
| collapse | 615.26 | 0.00 | 615.26 |
| full chunk | 499.07 | 0.00 | 499.07 |
| expert up | 1400.75 | 1021.70 | 379.04 |
| tile2d | 366.51 | 0.00 | 366.51 |
| latent down | 470.47 | 172.42 | 298.04 |
| host | 254.20 | 0.00 | 254.20 |
| open projections | 511.34 | 279.17 | 232.16 |
| norm3072 | 200.93 | 0.00 | 200.93 |
| vocabulary | 520.20 | 330.91 | 189.28 |
| stage2 expert up | 572.77 | 412.26 | 160.51 |
| attention output | 264.13 | 108.57 | 155.56 |
| ep | 135.14 | 0.00 | 135.14 |
| ffn down | 149.67 | 62.04 | 87.63 |
| attention | 79.75 | 0.00 | 79.75 |
| index projection | 86.77 | 15.51 | 71.26 |
| embedding open | 55.17 | 0.00 | 55.17 |
| group | 36.93 | 0.00 | 36.93 |
