# Nano fast · joint2 · M 8 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 15.7157 ms, submit through join 15.4320 ms.
DERIVED scaling factor 0.910864 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 2516.68 | 0.00 | 2516.68 |
| exchange mix | 1292.13 | 0.00 | 1292.13 |
| combined projections | 1836.31 | 714.81 | 1121.50 |
| stage1 routing | 1100.85 | 0.00 | 1100.85 |
| recur lanes large | 1044.00 | 0.00 | 1044.00 |
| ffn up | 1210.75 | 204.53 | 1006.21 |
| attention | 834.08 | 0.00 | 834.08 |
| expert down | 1477.13 | 865.23 | 611.90 |
| tile2d | 362.39 | 0.00 | 362.39 |
| open projections | 606.53 | 279.17 | 327.35 |
| host | 283.71 | 0.00 | 283.71 |
| collapse | 272.01 | 0.00 | 272.01 |
| expert up | 865.76 | 619.75 | 246.01 |
| norm3072 | 227.67 | 0.00 | 227.67 |
| latent down | 356.62 | 173.03 | 183.59 |
| attention output | 253.79 | 108.57 | 145.22 |
| ep | 130.84 | 0.00 | 130.84 |
| stage2 expert up | 358.27 | 246.02 | 112.25 |
| index projection | 113.15 | 15.51 | 97.64 |
| vocabulary | 422.07 | 330.91 | 91.16 |
| ffn down | 119.65 | 62.04 | 57.61 |
| embedding open | 31.35 | 0.00 | 31.35 |
