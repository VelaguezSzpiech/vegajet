# Nano fast · baseline · M 16 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 18.8415 ms, submit through join 18.4983 ms.
DERIVED scaling factor 0.930085 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| combined projections | 3172.78 | 1162.17 | 2010.61 |
| recur lanes large | 2004.48 | 0.00 | 2004.48 |
| row mix | 1886.21 | 0.00 | 1886.21 |
| stage1 routing | 1792.98 | 0.00 | 1792.98 |
| expert down | 2691.11 | 1453.51 | 1237.60 |
| index | 1134.52 | 0.00 | 1134.52 |
| ffn up | 1132.62 | 142.62 | 990.00 |
| expert up | 1637.95 | 1030.17 | 607.78 |
| full chunk | 490.45 | 0.00 | 490.45 |
| collapse | 372.44 | 0.00 | 372.44 |
| host | 343.20 | 0.00 | 343.20 |
| open projections | 437.29 | 186.12 | 251.17 |
| norm3072 | 211.20 | 0.00 | 211.20 |
| vocabulary | 505.22 | 330.91 | 174.31 |
| stage2 expert up | 573.38 | 423.34 | 150.04 |
| ep | 140.52 | 0.00 | 140.52 |
| attention output | 144.24 | 62.04 | 82.20 |
| attention | 77.76 | 0.00 | 77.76 |
| embedding open | 55.06 | 0.00 | 55.06 |
| group | 38.10 | 0.00 | 38.10 |
