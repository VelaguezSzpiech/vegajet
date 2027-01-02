# Nano fast · jointWave1 · M 1 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 6.6645 ms, submit through join 6.5366 ms.
DERIVED scaling factor 0.895345 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 678.07 | 0.00 | 678.07 |
| ffn up | 808.23 | 206.84 | 601.40 |
| combined projections | 1199.54 | 714.81 | 484.72 |
| attention | 462.31 | 0.00 | 462.31 |
| quick row | 314.62 | 0.00 | 314.62 |
| expert down | 442.30 | 182.06 | 260.24 |
| expert up | 380.09 | 128.59 | 251.50 |
| norm3072 | 212.66 | 0.00 | 212.66 |
| index | 206.56 | 0.00 | 206.56 |
| host | 127.88 | 0.00 | 127.88 |
| ep | 126.94 | 0.00 | 126.94 |
| open projections | 399.60 | 279.17 | 120.42 |
| attention output | 216.53 | 108.57 | 107.96 |
| latent down | 267.49 | 172.67 | 94.83 |
| solo down | 85.14 | 0.00 | 85.14 |
| stage2 expert up | 135.96 | 51.65 | 84.31 |
| index projection | 85.40 | 15.51 | 69.89 |
| ffn down | 102.70 | 62.04 | 40.66 |
| group | 35.29 | 0.00 | 35.29 |
| vocabulary | 365.30 | 330.79 | 34.51 |
| embedding open | 11.84 | 0.00 | 11.84 |
