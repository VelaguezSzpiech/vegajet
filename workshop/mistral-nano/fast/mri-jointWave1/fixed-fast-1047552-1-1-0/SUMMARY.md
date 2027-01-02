# Nano fast · jointWave1 · M 1 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 7.1876 ms, submit through join 7.0548 ms.
DERIVED scaling factor 0.885553 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 739.85 | 0.00 | 739.85 |
| exchange mix | 691.31 | 0.00 | 691.31 |
| ffn up | 792.77 | 207.20 | 585.57 |
| attention | 466.73 | 0.00 | 466.73 |
| combined projections | 1179.67 | 714.81 | 464.86 |
| quick row | 316.04 | 0.00 | 316.04 |
| expert down | 434.26 | 181.75 | 252.51 |
| expert up | 380.59 | 129.20 | 251.39 |
| norm3072 | 211.92 | 0.00 | 211.92 |
| host | 132.78 | 0.00 | 132.78 |
| ep | 124.30 | 0.00 | 124.30 |
| open projections | 398.78 | 279.17 | 119.61 |
| latent down | 286.42 | 172.91 | 113.51 |
| attention output | 216.29 | 108.57 | 107.72 |
| stage2 expert up | 138.98 | 51.50 | 87.49 |
| solo down | 84.06 | 0.00 | 84.06 |
| index projection | 84.62 | 15.51 | 69.11 |
| ffn down | 99.67 | 62.04 | 37.63 |
| group | 35.28 | 0.00 | 35.28 |
| vocabulary | 361.60 | 330.91 | 30.69 |
| embedding open | 11.68 | 0.00 | 11.68 |
