# Nano fast · jointWave2c · M 1 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 7.3982 ms, submit through join 7.2550 ms.
DERIVED scaling factor 0.887744 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| row mix i8 | 788.20 | 0.00 | 788.20 |
| index | 742.07 | 0.00 | 742.07 |
| ffn up | 828.37 | 206.23 | 622.14 |
| combined projections | 1184.11 | 714.81 | 469.29 |
| attention | 467.57 | 0.00 | 467.57 |
| quick row | 319.07 | 0.00 | 319.07 |
| expert down | 487.50 | 181.15 | 306.35 |
| expert up | 380.49 | 129.05 | 251.44 |
| norm3072 | 208.70 | 0.00 | 208.70 |
| host | 143.28 | 0.00 | 143.28 |
| open projections | 401.24 | 279.17 | 122.06 |
| ep | 118.98 | 0.00 | 118.98 |
| latent down | 289.37 | 172.42 | 116.94 |
| attention output | 222.54 | 108.57 | 113.97 |
| stage2 expert up | 137.64 | 51.80 | 85.84 |
| solo down | 84.12 | 0.00 | 84.12 |
| index projection | 84.50 | 15.51 | 68.99 |
| ffn down | 100.66 | 62.04 | 38.62 |
| group | 35.26 | 0.00 | 35.26 |
| vocabulary | 362.44 | 330.91 | 31.52 |
| embedding open | 12.13 | 0.00 | 12.13 |
