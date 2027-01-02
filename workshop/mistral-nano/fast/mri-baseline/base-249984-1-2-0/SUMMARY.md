# Nano fast · baseline · M 2 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 8.8063 ms, submit through join 8.5093 ms.
DERIVED scaling factor 0.900007 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| combined projections | 2257.15 | 1166.41 | 1090.73 |
| exchange mix | 733.15 | 0.00 | 733.15 |
| ffn up | 726.77 | 144.92 | 581.86 |
| stage1 routing | 522.44 | 0.00 | 522.44 |
| attention | 458.64 | 0.00 | 458.64 |
| recur lanes large | 413.21 | 0.00 | 413.21 |
| expert up | 639.87 | 231.79 | 408.08 |
| index | 378.43 | 0.00 | 378.43 |
| collapse | 305.43 | 0.00 | 305.43 |
| host | 296.93 | 0.00 | 296.93 |
| expert down | 616.58 | 324.76 | 291.82 |
| norm3072 | 212.08 | 0.00 | 212.08 |
| open projections | 352.15 | 186.12 | 166.04 |
| ep | 134.21 | 0.00 | 134.21 |
| stage2 expert up | 182.45 | 91.09 | 91.36 |
| attention output | 140.51 | 62.04 | 78.47 |
| vocabulary | 384.84 | 330.91 | 53.93 |
| group | 36.58 | 0.00 | 36.58 |
| embedding open | 14.87 | 0.00 | 14.87 |
