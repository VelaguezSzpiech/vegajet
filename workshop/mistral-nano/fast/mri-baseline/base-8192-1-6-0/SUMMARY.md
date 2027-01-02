# Nano fast · baseline · M 6 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 11.4709 ms, submit through join 11.2368 ms.
DERIVED scaling factor 0.913379 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| combined projections | 2591.77 | 1164.11 | 1427.66 |
| exchange mix | 1137.78 | 0.00 | 1137.78 |
| stage1 routing | 876.92 | 0.00 | 876.92 |
| recur lanes large | 847.14 | 0.00 | 847.14 |
| ffn up | 858.25 | 143.34 | 714.90 |
| expert down | 1232.55 | 733.13 | 499.42 |
| attention | 484.38 | 0.00 | 484.38 |
| expert up | 974.50 | 522.38 | 452.12 |
| collapse | 308.21 | 0.00 | 308.21 |
| host | 234.07 | 0.00 | 234.07 |
| open projections | 418.91 | 186.12 | 232.80 |
| index | 232.66 | 0.00 | 232.66 |
| norm3072 | 205.88 | 0.00 | 205.88 |
| ep | 132.37 | 0.00 | 132.37 |
| stage2 expert up | 319.97 | 209.55 | 110.42 |
| vocabulary | 414.13 | 330.91 | 83.21 |
| attention output | 138.65 | 62.04 | 76.61 |
| group | 36.57 | 0.00 | 36.57 |
| embedding open | 26.16 | 0.00 | 26.16 |
