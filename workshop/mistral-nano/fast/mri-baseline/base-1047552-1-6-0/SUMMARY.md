# Nano fast · baseline · M 6 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 14.9407 ms, submit through join 14.6305 ms.
DERIVED scaling factor 0.927507 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 3408.62 | 0.00 | 3408.62 |
| combined projections | 2646.10 | 1160.23 | 1485.87 |
| exchange mix | 1168.18 | 0.00 | 1168.18 |
| stage1 routing | 893.30 | 0.00 | 893.30 |
| recur lanes large | 865.29 | 0.00 | 865.29 |
| ffn up | 899.27 | 143.71 | 755.57 |
| expert down | 1225.42 | 693.05 | 532.37 |
| attention | 517.73 | 0.00 | 517.73 |
| expert up | 977.85 | 496.71 | 481.14 |
| collapse | 319.03 | 0.00 | 319.03 |
| host | 310.29 | 0.00 | 310.29 |
| open projections | 420.83 | 186.12 | 234.71 |
| norm3072 | 212.66 | 0.00 | 212.66 |
| ep | 136.45 | 0.00 | 136.45 |
| stage2 expert up | 312.12 | 193.76 | 118.37 |
| vocabulary | 419.60 | 330.91 | 88.69 |
| attention output | 143.36 | 62.04 | 81.32 |
| group | 38.03 | 0.00 | 38.03 |
| embedding open | 26.60 | 0.00 | 26.60 |
