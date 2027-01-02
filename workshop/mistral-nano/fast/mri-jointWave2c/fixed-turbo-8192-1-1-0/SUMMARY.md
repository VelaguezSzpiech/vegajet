# Nano fast · jointWave2c · M 1 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 6.8656 ms, submit through join 6.7189 ms.
DERIVED scaling factor 0.893989 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| row mix i8 | 796.77 | 0.00 | 796.77 |
| ffn up | 833.79 | 206.23 | 627.56 |
| combined projections | 1197.29 | 714.81 | 482.48 |
| attention | 457.82 | 0.00 | 457.82 |
| quick row | 321.26 | 0.00 | 321.26 |
| expert down | 485.79 | 181.30 | 304.49 |
| expert up | 377.03 | 128.59 | 248.43 |
| norm3072 | 209.47 | 0.00 | 209.47 |
| index | 206.90 | 0.00 | 206.90 |
| host | 146.71 | 0.00 | 146.71 |
| ep | 122.15 | 0.00 | 122.15 |
| open projections | 398.59 | 279.17 | 119.41 |
| attention output | 220.86 | 108.57 | 112.30 |
| latent down | 269.05 | 172.67 | 96.39 |
| solo down | 85.68 | 0.00 | 85.68 |
| stage2 expert up | 133.78 | 51.35 | 82.43 |
| index projection | 85.37 | 15.51 | 69.86 |
| ffn down | 102.71 | 62.04 | 40.67 |
| vocabulary | 367.95 | 330.79 | 37.16 |
| group | 34.60 | 0.00 | 34.60 |
| embedding open | 12.05 | 0.00 | 12.05 |
