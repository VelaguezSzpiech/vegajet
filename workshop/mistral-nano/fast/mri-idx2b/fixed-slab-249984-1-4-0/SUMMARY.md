# Nano fast · idx2b · M 4 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 10.3905 ms, submit through join 10.1597 ms.
DERIVED scaling factor 0.900020 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 904.81 | 0.00 | 904.81 |
| ffn up | 895.74 | 205.75 | 689.99 |
| stage1 routing | 685.71 | 0.00 | 685.71 |
| recur lanes large | 642.69 | 0.00 | 642.69 |
| combined projections | 1285.05 | 714.81 | 570.23 |
| index | 551.64 | 0.00 | 551.64 |
| collapse | 530.98 | 0.00 | 530.98 |
| attention | 469.77 | 0.00 | 469.77 |
| expert down | 981.96 | 561.25 | 420.71 |
| tile2d | 315.65 | 0.00 | 315.65 |
| host | 230.76 | 0.00 | 230.76 |
| expert up | 610.36 | 404.83 | 205.53 |
| norm3072 | 205.38 | 0.00 | 205.38 |
| open projections | 460.49 | 279.17 | 181.31 |
| latent down | 336.90 | 171.58 | 165.32 |
| attention output | 248.80 | 108.57 | 140.23 |
| ep | 126.33 | 0.00 | 126.33 |
| stage2 expert up | 254.67 | 155.49 | 99.18 |
| index projection | 83.99 | 15.51 | 68.48 |
| ffn down | 123.05 | 62.04 | 61.01 |
| vocabulary | 388.09 | 330.91 | 57.18 |
| group | 37.15 | 0.00 | 37.15 |
| embedding open | 20.52 | 0.00 | 20.52 |
