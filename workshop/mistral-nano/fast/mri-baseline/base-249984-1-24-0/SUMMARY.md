# Nano fast · baseline · M 24 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 25.3111 ms, submit through join 24.9640 ms.
DERIVED scaling factor 0.943611 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| recur lanes large | 2994.42 | 0.00 | 2994.42 |
| combined projections | 4160.53 | 1166.17 | 2994.36 |
| stage1 routing | 2599.72 | 0.00 | 2599.72 |
| row mix | 2569.68 | 0.00 | 2569.68 |
| expert down | 3803.70 | 1802.60 | 2001.10 |
| index | 1467.16 | 0.00 | 1467.16 |
| ffn up | 1471.73 | 142.50 | 1329.24 |
| expert up | 2212.24 | 1278.73 | 933.51 |
| full chunk | 607.38 | 0.00 | 607.38 |
| collapse | 485.43 | 0.00 | 485.43 |
| host | 347.13 | 0.00 | 347.13 |
| open projections | 501.17 | 186.12 | 315.05 |
| stage2 expert up | 785.08 | 522.49 | 262.59 |
| vocabulary | 582.40 | 330.91 | 251.48 |
| norm3072 | 222.62 | 0.00 | 222.62 |
| ep | 143.09 | 0.00 | 143.09 |
| attention | 95.49 | 0.00 | 95.49 |
| attention output | 146.98 | 62.04 | 84.94 |
| embedding open | 78.02 | 0.00 | 78.02 |
| group | 37.10 | 0.00 | 37.10 |
