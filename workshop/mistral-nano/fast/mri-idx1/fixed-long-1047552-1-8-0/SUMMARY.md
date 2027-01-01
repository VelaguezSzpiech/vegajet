# Nano fast · idx1 · M 8 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 15.2295 ms, submit through join 14.9927 ms.
DERIVED scaling factor 0.919380 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 2388.00 | 0.00 | 2388.00 |
| exchange mix | 1347.44 | 0.00 | 1347.44 |
| recur lanes large | 1095.53 | 0.00 | 1095.53 |
| stage1 routing | 1055.71 | 0.00 | 1055.71 |
| attention | 840.75 | 0.00 | 840.75 |
| ffn up | 975.79 | 205.14 | 770.65 |
| combined projections | 1471.93 | 714.81 | 757.11 |
| expert down | 1498.30 | 871.88 | 626.42 |
| collapse | 545.27 | 0.00 | 545.27 |
| tile2d | 371.36 | 0.00 | 371.36 |
| expert up | 888.16 | 622.73 | 265.42 |
| host | 236.81 | 0.00 | 236.81 |
| norm3072 | 206.93 | 0.00 | 206.93 |
| open projections | 479.22 | 279.17 | 200.04 |
| latent down | 366.28 | 172.91 | 193.37 |
| attention output | 251.76 | 108.57 | 143.20 |
| ep | 132.91 | 0.00 | 132.91 |
| stage2 expert up | 365.69 | 248.95 | 116.74 |
| vocabulary | 427.84 | 330.91 | 96.93 |
| index projection | 86.16 | 15.51 | 70.65 |
| ffn down | 129.49 | 62.04 | 67.45 |
| group | 36.48 | 0.00 | 36.48 |
| embedding open | 31.66 | 0.00 | 31.66 |
