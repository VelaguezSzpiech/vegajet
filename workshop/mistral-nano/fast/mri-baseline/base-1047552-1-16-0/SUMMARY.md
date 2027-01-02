# Nano fast · baseline · M 16 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 22.6146 ms, submit through join 22.2868 ms.
DERIVED scaling factor 0.937746 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 4732.95 | 0.00 | 4732.95 |
| combined projections | 3207.43 | 1166.65 | 2040.77 |
| recur lanes large | 2020.20 | 0.00 | 2020.20 |
| row mix | 1904.49 | 0.00 | 1904.49 |
| stage1 routing | 1815.36 | 0.00 | 1815.36 |
| expert down | 2688.52 | 1433.06 | 1255.46 |
| ffn up | 1180.32 | 142.62 | 1037.71 |
| expert up | 1661.65 | 1021.70 | 639.94 |
| full chunk | 497.87 | 0.00 | 497.87 |
| collapse | 376.71 | 0.00 | 376.71 |
| host | 327.77 | 0.00 | 327.77 |
| open projections | 438.23 | 186.12 | 252.11 |
| norm3072 | 212.76 | 0.00 | 212.76 |
| vocabulary | 512.38 | 330.91 | 181.47 |
| stage2 expert up | 571.05 | 412.26 | 158.79 |
| ep | 144.98 | 0.00 | 144.98 |
| attention output | 147.75 | 62.04 | 85.71 |
| attention | 79.97 | 0.00 | 79.97 |
| embedding open | 55.59 | 0.00 | 55.59 |
| group | 38.64 | 0.00 | 38.64 |
