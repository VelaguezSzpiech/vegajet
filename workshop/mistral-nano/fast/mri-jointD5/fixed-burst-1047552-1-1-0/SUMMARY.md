# Nano fast · jointD5 · M 1 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 8.0924 ms, submit through join 7.8963 ms.
DERIVED scaling factor 0.869562 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 725.50 | 0.00 | 725.50 |
| exchange mix | 641.56 | 0.00 | 641.56 |
| ffn up | 760.97 | 206.71 | 554.26 |
| collapse | 502.53 | 0.00 | 502.53 |
| attention | 456.93 | 0.00 | 456.93 |
| stage1 routing | 411.85 | 0.00 | 411.85 |
| combined projections | 1102.43 | 710.94 | 391.49 |
| recur lanes large | 306.69 | 0.00 | 306.69 |
| tile2d | 261.32 | 0.00 | 261.32 |
| expert down | 426.67 | 181.15 | 245.52 |
| norm3072 | 201.46 | 0.00 | 201.46 |
| host | 196.12 | 0.00 | 196.12 |
| expert up | 301.78 | 129.80 | 171.98 |
| latent down | 317.13 | 172.42 | 144.71 |
| ep | 123.51 | 0.00 | 123.51 |
| attention output | 229.52 | 108.57 | 120.95 |
| open projections | 387.72 | 279.17 | 108.55 |
| stage2 expert up | 139.23 | 51.65 | 87.59 |
| index projection | 78.99 | 15.51 | 63.48 |
| ffn down | 113.91 | 62.04 | 51.87 |
| group | 35.85 | 0.00 | 35.85 |
| vocabulary | 359.18 | 330.91 | 28.26 |
| embedding open | 11.57 | 0.00 | 11.57 |
