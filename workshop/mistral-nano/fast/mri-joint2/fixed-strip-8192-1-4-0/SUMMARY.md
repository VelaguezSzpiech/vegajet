# Nano fast · joint2 · M 4 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 9.7569 ms, submit through join 9.6035 ms.
DERIVED scaling factor 0.904968 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 1052.07 | 0.00 | 1052.07 |
| combined projections | 1471.13 | 709.00 | 762.13 |
| stage1 routing | 726.94 | 0.00 | 726.94 |
| ffn up | 849.62 | 206.71 | 642.90 |
| recur lanes large | 577.07 | 0.00 | 577.07 |
| attention | 464.80 | 0.00 | 464.80 |
| expert down | 971.46 | 544.69 | 426.77 |
| expert up | 708.40 | 388.49 | 319.91 |
| open projections | 562.40 | 279.17 | 283.22 |
| index | 216.89 | 0.00 | 216.89 |
| norm3072 | 215.64 | 0.00 | 215.64 |
| latent down | 336.46 | 172.18 | 164.27 |
| host | 153.40 | 0.00 | 153.40 |
| attention output | 241.20 | 108.57 | 132.64 |
| ep | 126.50 | 0.00 | 126.50 |
| slim down4 | 113.62 | 0.00 | 113.62 |
| collapse | 111.47 | 0.00 | 111.47 |
| stage2 expert up | 249.94 | 155.73 | 94.21 |
| index projection | 78.97 | 15.51 | 63.46 |
| ffn down | 121.02 | 62.04 | 58.99 |
| vocabulary | 387.48 | 330.91 | 56.57 |
| embedding open | 20.45 | 0.00 | 20.45 |
