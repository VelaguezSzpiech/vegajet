# Nano fast · controls · M 1 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 6.0786 ms, submit through join 5.7785 ms.
DERIVED scaling factor 0.880460 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 849.36 | 0.00 | 849.36 |
| attention | 565.43 | 52.10 | 513.33 |
| stage1 routing | 360.95 | 0.00 | 360.95 |
| host | 300.09 | 0.00 | 300.09 |
| tile2d | 281.15 | 0.00 | 281.15 |
| index | 232.48 | 0.00 | 232.48 |
| expert up | 405.93 | 182.36 | 223.57 |
| layernorm | 217.90 | 0.00 | 217.90 |
| ffn up | 388.71 | 207.93 | 180.78 |
| latent down | 316.90 | 171.82 | 145.08 |
| expert down | 250.05 | 130.26 | 119.79 |
| attention output | 216.21 | 106.63 | 109.58 |
| combined projections | 795.30 | 714.81 | 80.49 |
| index projection | 65.29 | 15.51 | 49.79 |
| open projections | 323.09 | 279.17 | 43.92 |
| collapse | 41.80 | 0.00 | 41.80 |
| vocabulary | 368.46 | 330.91 | 37.54 |
| ffn down | 89.53 | 62.04 | 27.49 |
| embedding open | 9.97 | 0.00 | 9.97 |
