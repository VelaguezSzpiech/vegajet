# Nano fast · controls · M 8 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 16.6844 ms, submit through join 16.4389 ms.
DERIVED scaling factor 0.921798 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 3701.42 | 0.00 | 3701.42 |
| exchange mix | 1360.46 | 0.00 | 1360.46 |
| recur lanes large | 1071.61 | 0.00 | 1071.61 |
| stage1 routing | 1066.89 | 0.00 | 1066.89 |
| attention | 846.76 | 0.00 | 846.76 |
| ffn up | 1004.17 | 205.26 | 798.91 |
| combined projections | 1484.06 | 713.84 | 770.21 |
| expert down | 1514.99 | 872.40 | 642.60 |
| collapse | 564.18 | 0.00 | 564.18 |
| tile2d | 381.59 | 0.00 | 381.59 |
| expert up | 901.37 | 622.69 | 278.69 |
| host | 245.49 | 0.00 | 245.49 |
| latent down | 380.92 | 172.30 | 208.62 |
| norm3072 | 203.90 | 0.00 | 203.90 |
| open projections | 476.35 | 279.17 | 197.17 |
| attention output | 258.25 | 108.57 | 149.68 |
| ep | 136.79 | 0.00 | 136.79 |
| stage2 expert up | 370.38 | 248.95 | 121.42 |
| vocabulary | 429.45 | 330.91 | 98.53 |
| index projection | 87.83 | 15.51 | 72.32 |
| ffn down | 127.91 | 62.04 | 65.87 |
| group | 37.54 | 0.00 | 37.54 |
| embedding open | 32.04 | 0.00 | 32.04 |
