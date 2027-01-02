# Nano fast · idx1 · M 4 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 10.0707 ms, submit through join 9.7640 ms.
DERIVED scaling factor 0.903657 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 866.32 | 0.00 | 866.32 |
| stage1 routing | 685.04 | 0.00 | 685.04 |
| ffn up | 889.96 | 205.50 | 684.45 |
| recur lanes large | 646.62 | 0.00 | 646.62 |
| combined projections | 1277.37 | 714.81 | 562.56 |
| collapse | 531.68 | 0.00 | 531.68 |
| attention | 467.01 | 0.00 | 467.01 |
| expert down | 979.20 | 554.49 | 424.71 |
| tile2d | 316.14 | 0.00 | 316.14 |
| host | 306.66 | 0.00 | 306.66 |
| index | 218.29 | 0.00 | 218.29 |
| norm3072 | 205.46 | 0.00 | 205.46 |
| expert up | 599.88 | 399.40 | 200.48 |
| open projections | 459.67 | 279.17 | 180.50 |
| latent down | 334.06 | 171.70 | 162.37 |
| attention output | 246.99 | 108.57 | 138.42 |
| ep | 126.33 | 0.00 | 126.33 |
| stage2 expert up | 255.19 | 155.49 | 99.70 |
| index projection | 87.00 | 15.51 | 71.49 |
| vocabulary | 391.97 | 330.91 | 61.06 |
| ffn down | 121.70 | 62.04 | 59.67 |
| group | 37.41 | 0.00 | 37.41 |
| embedding open | 20.75 | 0.00 | 20.75 |
