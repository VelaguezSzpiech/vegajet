# Nano fast · idx1 · M 6 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 11.5654 ms, submit through join 11.2611 ms.
DERIVED scaling factor 0.904575 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 1114.87 | 0.00 | 1114.87 |
| recur lanes large | 871.97 | 0.00 | 871.97 |
| stage1 routing | 870.20 | 0.00 | 870.20 |
| ffn up | 977.85 | 205.62 | 772.22 |
| combined projections | 1403.10 | 711.91 | 691.20 |
| collapse | 551.65 | 0.00 | 551.65 |
| expert down | 1223.31 | 733.21 | 490.10 |
| attention | 478.01 | 0.00 | 478.01 |
| tile2d | 356.15 | 0.00 | 356.15 |
| host | 304.29 | 0.00 | 304.29 |
| index | 230.38 | 0.00 | 230.38 |
| expert up | 752.82 | 523.49 | 229.33 |
| norm3072 | 205.59 | 0.00 | 205.59 |
| open projections | 479.32 | 279.17 | 200.14 |
| latent down | 354.16 | 172.30 | 181.86 |
| attention output | 249.48 | 108.57 | 140.91 |
| ep | 133.91 | 0.00 | 133.91 |
| stage2 expert up | 316.71 | 208.97 | 107.74 |
| vocabulary | 413.07 | 330.91 | 82.15 |
| index projection | 91.40 | 15.51 | 75.89 |
| ffn down | 124.29 | 62.04 | 62.25 |
| group | 36.54 | 0.00 | 36.54 |
| embedding open | 26.31 | 0.00 | 26.31 |
