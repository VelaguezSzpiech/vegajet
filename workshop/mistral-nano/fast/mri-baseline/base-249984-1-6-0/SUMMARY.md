# Nano fast · baseline · M 6 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 11.9947 ms, submit through join 11.7043 ms.
DERIVED scaling factor 0.908071 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| combined projections | 2588.84 | 1162.41 | 1426.43 |
| exchange mix | 1115.95 | 0.00 | 1115.95 |
| stage1 routing | 873.96 | 0.00 | 873.96 |
| recur lanes large | 844.98 | 0.00 | 844.98 |
| ffn up | 896.38 | 143.22 | 753.15 |
| index | 654.90 | 0.00 | 654.90 |
| expert down | 1247.58 | 729.65 | 517.93 |
| attention | 497.73 | 0.00 | 497.73 |
| expert up | 981.44 | 522.78 | 458.66 |
| collapse | 312.96 | 0.00 | 312.96 |
| host | 290.45 | 0.00 | 290.45 |
| open projections | 418.62 | 186.12 | 232.50 |
| norm3072 | 206.60 | 0.00 | 206.60 |
| ep | 134.32 | 0.00 | 134.32 |
| stage2 expert up | 315.94 | 205.81 | 110.13 |
| attention output | 141.44 | 62.04 | 79.40 |
| vocabulary | 410.30 | 330.91 | 79.39 |
| group | 36.69 | 0.00 | 36.69 |
| embedding open | 25.64 | 0.00 | 25.64 |
