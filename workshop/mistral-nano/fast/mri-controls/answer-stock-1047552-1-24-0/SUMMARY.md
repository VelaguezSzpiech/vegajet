# Nano fast · controls · M 24 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 29.7779 ms, submit through join 29.5340 ms.
DERIVED scaling factor 0.949341 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 5978.31 | 0.00 | 5978.31 |
| recur lanes large | 3001.06 | 0.00 | 3001.06 |
| stage1 routing | 2610.16 | 0.00 | 2610.16 |
| row mix | 2595.96 | 0.00 | 2595.96 |
| expert down | 3755.86 | 1751.70 | 2004.16 |
| combined projections | 2627.40 | 714.81 | 1912.58 |
| ffn up | 1618.29 | 204.53 | 1413.75 |
| collapse | 835.65 | 0.00 | 835.65 |
| expert up | 1908.21 | 1260.40 | 647.81 |
| full chunk | 614.49 | 0.00 | 614.49 |
| tile2d | 380.08 | 0.00 | 380.08 |
| latent down | 503.95 | 172.06 | 331.89 |
| open projections | 610.58 | 279.17 | 331.40 |
| stage2 expert up | 759.25 | 492.37 | 266.87 |
| vocabulary | 594.21 | 330.91 | 263.30 |
| host | 243.92 | 0.00 | 243.92 |
| norm3072 | 216.03 | 0.00 | 216.03 |
| attention output | 295.59 | 108.57 | 187.02 |
| ep | 143.65 | 0.00 | 143.65 |
| ffn down | 180.19 | 62.04 | 118.15 |
| attention | 94.93 | 0.00 | 94.93 |
| index projection | 95.39 | 15.51 | 79.88 |
| embedding open | 78.04 | 0.00 | 78.04 |
| group | 36.76 | 0.00 | 36.76 |
