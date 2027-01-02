# Nano fast · jointWave2c · M 1 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 7.2740 ms, submit through join 7.1316 ms.
DERIVED scaling factor 0.890076 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| row mix i8 | 778.57 | 0.00 | 778.57 |
| index | 653.11 | 0.00 | 653.11 |
| ffn up | 830.83 | 206.47 | 624.36 |
| combined projections | 1189.46 | 713.84 | 475.62 |
| attention | 460.60 | 0.00 | 460.60 |
| quick row | 318.50 | 0.00 | 318.50 |
| expert down | 477.52 | 181.30 | 296.22 |
| expert up | 379.01 | 128.59 | 250.42 |
| norm3072 | 209.17 | 0.00 | 209.17 |
| host | 142.46 | 0.00 | 142.46 |
| ep | 119.04 | 0.00 | 119.04 |
| open projections | 397.78 | 279.17 | 118.61 |
| attention output | 223.58 | 108.57 | 115.01 |
| latent down | 277.44 | 172.79 | 104.66 |
| solo down | 84.43 | 0.00 | 84.43 |
| stage2 expert up | 134.45 | 51.95 | 82.50 |
| index projection | 84.77 | 15.51 | 69.26 |
| ffn down | 101.74 | 62.04 | 39.70 |
| group | 35.35 | 0.00 | 35.35 |
| vocabulary | 364.20 | 330.91 | 33.28 |
| embedding open | 12.01 | 0.00 | 12.01 |
