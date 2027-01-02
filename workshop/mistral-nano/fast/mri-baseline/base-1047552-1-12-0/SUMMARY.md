# Nano fast · baseline · M 12 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 19.5490 ms, submit through join 19.1787 ms.
DERIVED scaling factor 0.926715 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 4150.94 | 0.00 | 4150.94 |
| combined projections | 3045.63 | 1166.05 | 1879.58 |
| row mix | 1621.42 | 0.00 | 1621.42 |
| recur lanes large | 1547.50 | 0.00 | 1547.50 |
| stage1 routing | 1433.63 | 0.00 | 1433.63 |
| ffn up | 1097.08 | 142.62 | 954.47 |
| expert down | 2101.90 | 1215.79 | 886.11 |
| expert up | 1414.87 | 868.33 | 546.54 |
| full chunk | 385.96 | 0.00 | 385.96 |
| host | 370.29 | 0.00 | 370.29 |
| collapse | 342.37 | 0.00 | 342.37 |
| open projections | 443.41 | 186.12 | 257.30 |
| norm3072 | 212.59 | 0.00 | 212.59 |
| vocabulary | 472.85 | 330.91 | 141.93 |
| ep | 136.08 | 0.00 | 136.08 |
| stage2 expert up | 478.37 | 347.46 | 130.91 |
| attention output | 144.05 | 62.04 | 82.01 |
| attention | 68.98 | 0.00 | 68.98 |
| embedding open | 43.15 | 0.00 | 43.15 |
| group | 37.96 | 0.00 | 37.96 |
