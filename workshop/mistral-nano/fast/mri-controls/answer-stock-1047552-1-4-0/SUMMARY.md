# Nano fast · controls · M 4 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 12.9808 ms, submit through join 12.7363 ms.
DERIVED scaling factor 0.916799 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 3013.59 | 0.00 | 3013.59 |
| exchange mix | 886.51 | 0.00 | 886.51 |
| ffn up | 917.20 | 205.99 | 711.21 |
| stage1 routing | 699.70 | 0.00 | 699.70 |
| recur lanes large | 633.58 | 0.00 | 633.58 |
| combined projections | 1300.94 | 714.81 | 586.12 |
| collapse | 536.88 | 0.00 | 536.88 |
| attention | 486.75 | 0.00 | 486.75 |
| expert down | 1014.79 | 535.95 | 478.84 |
| tile2d | 320.70 | 0.00 | 320.70 |
| host | 244.56 | 0.00 | 244.56 |
| expert up | 608.57 | 388.26 | 220.31 |
| norm3072 | 209.29 | 0.00 | 209.29 |
| open projections | 467.97 | 279.17 | 188.80 |
| latent down | 349.12 | 172.30 | 176.81 |
| attention output | 251.13 | 108.57 | 142.56 |
| ep | 127.47 | 0.00 | 127.47 |
| stage2 expert up | 251.13 | 147.52 | 103.61 |
| index projection | 84.79 | 15.51 | 69.28 |
| vocabulary | 394.26 | 330.91 | 63.35 |
| ffn down | 123.44 | 62.04 | 61.40 |
| group | 37.77 | 0.00 | 37.77 |
| embedding open | 20.72 | 0.00 | 20.72 |
