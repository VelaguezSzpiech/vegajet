# Nano fast · jointD5 · M 1 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 7.5411 ms, submit through join 7.3344 ms.
DERIVED scaling factor 0.865451 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 636.38 | 0.00 | 636.38 |
| ffn up | 754.19 | 206.47 | 547.72 |
| collapse | 506.59 | 0.00 | 506.59 |
| attention | 446.04 | 0.00 | 446.04 |
| stage1 routing | 397.06 | 0.00 | 397.06 |
| combined projections | 1106.67 | 712.88 | 393.79 |
| recur lanes large | 306.96 | 0.00 | 306.96 |
| expert down | 445.86 | 181.00 | 264.86 |
| tile2d | 261.12 | 0.00 | 261.12 |
| host | 206.74 | 0.00 | 206.74 |
| index | 203.95 | 0.00 | 203.95 |
| norm3072 | 197.01 | 0.00 | 197.01 |
| expert up | 296.96 | 129.65 | 167.31 |
| latent down | 305.44 | 172.18 | 133.25 |
| ep | 123.14 | 0.00 | 123.14 |
| attention output | 227.71 | 108.57 | 119.14 |
| open projections | 386.68 | 279.17 | 107.51 |
| stage2 expert up | 134.73 | 51.95 | 82.78 |
| index projection | 78.85 | 15.51 | 63.34 |
| ffn down | 115.00 | 62.04 | 52.96 |
| group | 35.92 | 0.00 | 35.92 |
| vocabulary | 356.84 | 330.91 | 25.93 |
| embedding open | 11.30 | 0.00 | 11.30 |
