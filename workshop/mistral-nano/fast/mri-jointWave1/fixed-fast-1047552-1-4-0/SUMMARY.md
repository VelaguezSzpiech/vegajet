# Nano fast · jointWave1 · M 4 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 10.4728 ms, submit through join 10.2750 ms.
DERIVED scaling factor 0.899466 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1559.43 | 0.00 | 1559.43 |
| exchange mix | 914.83 | 0.00 | 914.83 |
| ffn up | 818.43 | 205.87 | 612.56 |
| combined projections | 1231.08 | 714.81 | 516.27 |
| attention | 488.18 | 0.00 | 488.18 |
| collapse | 439.37 | 0.00 | 439.37 |
| expert down | 927.09 | 521.56 | 405.52 |
| stage1 routing | 402.19 | 0.00 | 402.19 |
| recur lanes large | 349.44 | 0.00 | 349.44 |
| tile2d | 310.82 | 0.00 | 310.82 |
| norm3072 | 217.68 | 0.00 | 217.68 |
| expert up | 584.94 | 373.46 | 211.48 |
| host | 197.89 | 0.00 | 197.89 |
| open projections | 453.67 | 279.17 | 174.49 |
| latent down | 339.36 | 172.18 | 167.18 |
| attention output | 245.51 | 108.57 | 136.94 |
| ep | 127.30 | 0.00 | 127.30 |
| stage2 expert up | 249.33 | 147.29 | 102.04 |
| index projection | 88.14 | 15.51 | 72.63 |
| ffn down | 122.36 | 62.04 | 60.32 |
| vocabulary | 384.90 | 330.91 | 53.99 |
| embedding open | 20.90 | 0.00 | 20.90 |
