# Nano fast · baseline · M 2 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 11.0760 ms, submit through join 10.6640 ms.
DERIVED scaling factor 0.906102 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 2575.29 | 0.00 | 2575.29 |
| combined projections | 2266.92 | 1165.93 | 1100.99 |
| exchange mix | 703.03 | 0.00 | 703.03 |
| ffn up | 728.22 | 144.80 | 583.42 |
| stage1 routing | 522.57 | 0.00 | 522.57 |
| attention | 468.85 | 0.00 | 468.85 |
| recur lanes large | 412.31 | 0.00 | 412.31 |
| host | 412.02 | 0.00 | 412.02 |
| expert up | 637.39 | 229.75 | 407.64 |
| collapse | 301.26 | 0.00 | 301.26 |
| expert down | 594.91 | 318.54 | 276.37 |
| norm3072 | 211.77 | 0.00 | 211.77 |
| open projections | 351.79 | 186.12 | 165.67 |
| ep | 133.63 | 0.00 | 133.63 |
| stage2 expert up | 180.46 | 88.25 | 92.21 |
| attention output | 139.07 | 62.04 | 77.03 |
| vocabulary | 385.42 | 330.91 | 54.51 |
| group | 36.03 | 0.00 | 36.03 |
| embedding open | 15.08 | 0.00 | 15.08 |
