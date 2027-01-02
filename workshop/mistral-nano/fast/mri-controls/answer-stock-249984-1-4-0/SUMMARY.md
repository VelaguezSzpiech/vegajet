# Nano fast · controls · M 4 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 10.4208 ms, submit through join 10.1262 ms.
DERIVED scaling factor 0.898215 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 907.13 | 0.00 | 907.13 |
| ffn up | 897.14 | 205.38 | 691.76 |
| stage1 routing | 685.05 | 0.00 | 685.05 |
| recur lanes large | 620.74 | 0.00 | 620.74 |
| combined projections | 1283.01 | 712.88 | 570.14 |
| index | 550.93 | 0.00 | 550.93 |
| collapse | 525.99 | 0.00 | 525.99 |
| attention | 470.77 | 0.00 | 470.77 |
| expert down | 980.56 | 561.25 | 419.32 |
| tile2d | 314.48 | 0.00 | 314.48 |
| host | 294.69 | 0.00 | 294.69 |
| norm3072 | 204.61 | 0.00 | 204.61 |
| expert up | 608.31 | 404.81 | 203.50 |
| open projections | 464.13 | 279.17 | 184.95 |
| latent down | 338.70 | 171.94 | 166.76 |
| attention output | 249.45 | 108.57 | 140.88 |
| ep | 125.10 | 0.00 | 125.10 |
| stage2 expert up | 252.97 | 155.08 | 97.90 |
| index projection | 82.96 | 15.51 | 67.45 |
| ffn down | 120.97 | 62.04 | 58.93 |
| vocabulary | 385.87 | 330.91 | 54.96 |
| group | 36.83 | 0.00 | 36.83 |
| embedding open | 20.44 | 0.00 | 20.44 |
