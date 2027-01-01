# Nano fast · joint2 · M 4 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 11.1753 ms, submit through join 10.9948 ms.
DERIVED scaling factor 0.906518 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1574.74 | 0.00 | 1574.74 |
| exchange mix | 1034.59 | 0.00 | 1034.59 |
| combined projections | 1473.41 | 711.91 | 761.50 |
| stage1 routing | 728.42 | 0.00 | 728.42 |
| ffn up | 868.27 | 206.59 | 661.68 |
| recur lanes large | 576.50 | 0.00 | 576.50 |
| attention | 491.01 | 0.00 | 491.01 |
| expert down | 974.57 | 521.92 | 452.65 |
| expert up | 701.21 | 373.46 | 327.75 |
| open projections | 559.97 | 279.17 | 280.80 |
| norm3072 | 215.86 | 0.00 | 215.86 |
| host | 180.49 | 0.00 | 180.49 |
| latent down | 349.79 | 172.18 | 177.61 |
| attention output | 240.70 | 108.57 | 132.13 |
| ep | 127.05 | 0.00 | 127.05 |
| slim down4 | 113.68 | 0.00 | 113.68 |
| collapse | 110.22 | 0.00 | 110.22 |
| stage2 expert up | 248.31 | 148.82 | 99.49 |
| index projection | 79.54 | 15.51 | 64.03 |
| vocabulary | 387.95 | 330.91 | 57.04 |
| ffn down | 118.55 | 62.04 | 56.51 |
| embedding open | 20.44 | 0.00 | 20.44 |
