# Nano fast · jointWave2c · M 12 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 16.3539 ms, submit through join 16.1801 ms.
DERIVED scaling factor 0.937998 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 3627.58 | 0.00 | 3627.58 |
| row mix i8 | 1248.43 | 0.00 | 1248.43 |
| combined projections | 1681.94 | 714.81 | 967.13 |
| ffn up | 1114.47 | 204.78 | 909.69 |
| expert down | 1885.40 | 1094.70 | 790.70 |
| recur lanes large | 781.32 | 0.00 | 781.32 |
| collapse | 593.10 | 0.00 | 593.10 |
| stage1 routing | 426.30 | 0.00 | 426.30 |
| tile2d | 399.82 | 0.00 | 399.82 |
| full chunk | 395.20 | 0.00 | 395.20 |
| expert up | 1108.66 | 786.97 | 321.69 |
| latent down | 458.08 | 172.06 | 286.02 |
| open projections | 528.72 | 279.17 | 249.54 |
| norm3072 | 217.22 | 0.00 | 217.22 |
| host | 173.78 | 0.00 | 173.78 |
| attention output | 272.38 | 108.57 | 163.81 |
| stage2 expert up | 452.04 | 307.73 | 144.31 |
| vocabulary | 474.10 | 330.91 | 143.19 |
| ep | 133.65 | 0.00 | 133.65 |
| ffn down | 138.16 | 62.04 | 76.12 |
| index projection | 90.22 | 15.51 | 74.71 |
| attention | 69.97 | 0.00 | 69.97 |
| embedding open | 44.99 | 0.00 | 44.99 |
| group | 38.35 | 0.00 | 38.35 |
