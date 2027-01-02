# Nano fast · jointPathC · M 1 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 6.8960 ms, submit through join 6.7437 ms.
DERIVED scaling factor 0.897975 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| row mix i8 | 787.36 | 0.00 | 787.36 |
| ffn up | 836.16 | 206.11 | 630.05 |
| combined projections | 1197.60 | 714.81 | 482.79 |
| attention | 462.27 | 0.00 | 462.27 |
| expert down | 469.27 | 180.85 | 288.42 |
| tail quick | 263.59 | 0.00 | 263.59 |
| norm3072 | 236.16 | 0.00 | 236.16 |
| expert up | 364.04 | 129.50 | 234.54 |
| index | 208.27 | 0.00 | 208.27 |
| host | 152.30 | 0.00 | 152.30 |
| ep | 129.91 | 0.00 | 129.91 |
| open projections | 404.33 | 279.17 | 125.15 |
| quick row | 110.71 | 0.00 | 110.71 |
| attention output | 217.54 | 108.57 | 108.97 |
| latent down | 273.92 | 171.94 | 101.98 |
| solo down | 85.12 | 0.00 | 85.12 |
| stage2 expert up | 129.85 | 51.95 | 77.90 |
| index projection | 85.27 | 15.51 | 69.76 |
| ffn down | 102.61 | 62.04 | 40.57 |
| vocabulary | 367.67 | 330.79 | 36.87 |
| embedding open | 12.06 | 0.00 | 12.06 |
