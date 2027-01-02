# Nano fast · baseline · M 12 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 16.0862 ms, submit through join 15.7264 ms.
DERIVED scaling factor 0.909821 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| combined projections | 2998.11 | 1165.56 | 1832.55 |
| row mix | 1568.57 | 0.00 | 1568.57 |
| recur lanes large | 1521.95 | 0.00 | 1521.95 |
| stage1 routing | 1406.76 | 0.00 | 1406.76 |
| index | 950.33 | 0.00 | 950.33 |
| ffn up | 1057.61 | 142.74 | 914.87 |
| expert down | 2089.24 | 1241.02 | 848.21 |
| expert up | 1396.50 | 878.64 | 517.86 |
| full chunk | 380.92 | 0.00 | 380.92 |
| host | 359.80 | 0.00 | 359.80 |
| collapse | 339.65 | 0.00 | 339.65 |
| open projections | 441.92 | 186.12 | 255.80 |
| norm3072 | 208.20 | 0.00 | 208.20 |
| ep | 133.85 | 0.00 | 133.85 |
| vocabulary | 463.50 | 330.91 | 132.59 |
| stage2 expert up | 481.33 | 360.49 | 120.85 |
| attention output | 141.93 | 62.04 | 79.89 |
| attention | 65.94 | 0.00 | 65.94 |
| embedding open | 42.87 | 0.00 | 42.87 |
| group | 37.16 | 0.00 | 37.16 |
