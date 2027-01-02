# Nano fast · jointWave1 · M 12 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 17.1242 ms, submit through join 16.5611 ms.
DERIVED scaling factor 0.937361 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 3614.68 | 0.00 | 3614.68 |
| row mix | 1570.99 | 0.00 | 1570.99 |
| combined projections | 1686.67 | 713.84 | 972.83 |
| expert down | 1993.72 | 1096.00 | 897.71 |
| ffn up | 1079.48 | 204.78 | 874.70 |
| recur lanes large | 768.05 | 0.00 | 768.05 |
| collapse | 585.41 | 0.00 | 585.41 |
| host | 563.18 | 0.00 | 563.18 |
| stage1 routing | 435.11 | 0.00 | 435.11 |
| tile2d | 401.03 | 0.00 | 401.03 |
| full chunk | 396.19 | 0.00 | 396.19 |
| expert up | 1107.54 | 786.90 | 320.64 |
| latent down | 457.57 | 172.42 | 285.15 |
| open projections | 525.12 | 279.17 | 245.95 |
| norm3072 | 217.62 | 0.00 | 217.62 |
| attention output | 269.15 | 108.57 | 160.58 |
| vocabulary | 483.50 | 330.91 | 152.59 |
| stage2 expert up | 450.15 | 308.38 | 141.76 |
| ep | 136.94 | 0.00 | 136.94 |
| ffn down | 140.52 | 62.04 | 78.48 |
| index projection | 89.56 | 15.51 | 74.05 |
| attention | 68.75 | 0.00 | 68.75 |
| embedding open | 44.86 | 0.00 | 44.86 |
| group | 38.46 | 0.00 | 38.46 |
