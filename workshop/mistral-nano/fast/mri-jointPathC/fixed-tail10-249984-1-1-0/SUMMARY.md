# Nano fast · jointPathC · M 1 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 7.3121 ms, submit through join 7.1525 ms.
DERIVED scaling factor 0.887641 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| row mix i8 | 782.62 | 0.00 | 782.62 |
| index | 653.14 | 0.00 | 653.14 |
| ffn up | 824.36 | 206.47 | 617.89 |
| combined projections | 1182.43 | 714.81 | 467.62 |
| attention | 459.62 | 0.00 | 459.62 |
| expert down | 480.20 | 180.09 | 300.11 |
| tail quick | 266.41 | 0.00 | 266.41 |
| norm3072 | 234.24 | 0.00 | 234.24 |
| expert up | 359.36 | 129.05 | 230.32 |
| host | 159.64 | 0.00 | 159.64 |
| ep | 128.00 | 0.00 | 128.00 |
| open projections | 402.44 | 279.17 | 123.27 |
| quick row | 109.69 | 0.00 | 109.69 |
| attention output | 216.80 | 108.57 | 108.23 |
| latent down | 278.79 | 171.58 | 107.21 |
| solo down | 84.33 | 0.00 | 84.33 |
| stage2 expert up | 128.45 | 51.80 | 76.65 |
| index projection | 84.44 | 15.51 | 68.93 |
| ffn down | 101.39 | 62.04 | 39.35 |
| vocabulary | 363.71 | 330.79 | 32.92 |
| embedding open | 12.04 | 0.00 | 12.04 |
