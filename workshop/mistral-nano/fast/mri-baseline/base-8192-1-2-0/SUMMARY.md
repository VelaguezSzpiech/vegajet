# Nano fast · baseline · M 2 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 8.3847 ms, submit through join 8.1612 ms.
DERIVED scaling factor 0.872504 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| combined projections | 2181.57 | 1166.29 | 1015.28 |
| exchange mix | 721.14 | 0.00 | 721.14 |
| ffn up | 715.77 | 144.92 | 570.85 |
| stage1 routing | 504.83 | 0.00 | 504.83 |
| attention | 442.50 | 0.00 | 442.50 |
| recur lanes large | 402.61 | 0.00 | 402.61 |
| expert up | 624.33 | 236.81 | 387.51 |
| expert down | 636.23 | 330.57 | 305.66 |
| collapse | 305.45 | 0.00 | 305.45 |
| host | 223.51 | 0.00 | 223.51 |
| norm3072 | 205.49 | 0.00 | 205.49 |
| index | 205.07 | 0.00 | 205.07 |
| open projections | 341.88 | 186.12 | 155.77 |
| ep | 133.04 | 0.00 | 133.04 |
| stage2 expert up | 180.01 | 94.00 | 86.01 |
| attention output | 137.54 | 62.04 | 75.50 |
| vocabulary | 373.43 | 330.91 | 42.52 |
| group | 35.98 | 0.00 | 35.98 |
| embedding open | 14.31 | 0.00 | 14.31 |
