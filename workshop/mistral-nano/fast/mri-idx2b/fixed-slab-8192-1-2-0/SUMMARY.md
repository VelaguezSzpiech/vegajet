# Nano fast · idx2b · M 2 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 8.3599 ms, submit through join 8.1432 ms.
DERIVED scaling factor 0.884723 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 699.64 | 0.00 | 699.64 |
| ffn up | 807.47 | 205.87 | 601.60 |
| collapse | 509.88 | 0.00 | 509.88 |
| stage1 routing | 502.63 | 0.00 | 502.63 |
| combined projections | 1159.23 | 712.88 | 446.36 |
| attention | 446.33 | 0.00 | 446.33 |
| recur lanes large | 419.11 | 0.00 | 419.11 |
| tile2d | 283.85 | 0.00 | 283.85 |
| expert down | 606.78 | 329.72 | 277.05 |
| host | 216.75 | 0.00 | 216.75 |
| index | 206.35 | 0.00 | 206.35 |
| norm3072 | 204.37 | 0.00 | 204.37 |
| expert up | 411.54 | 237.39 | 174.14 |
| latent down | 310.68 | 172.18 | 138.50 |
| attention output | 238.56 | 108.57 | 129.99 |
| ep | 125.74 | 0.00 | 125.74 |
| open projections | 402.05 | 279.17 | 122.88 |
| stage2 expert up | 181.09 | 94.27 | 86.81 |
| index projection | 83.20 | 15.51 | 67.69 |
| ffn down | 118.80 | 62.04 | 56.76 |
| vocabulary | 376.40 | 330.91 | 45.48 |
| group | 34.96 | 0.00 | 34.96 |
| embedding open | 14.51 | 0.00 | 14.51 |
