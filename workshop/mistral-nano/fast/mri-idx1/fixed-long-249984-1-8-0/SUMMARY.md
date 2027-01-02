# Nano fast · idx1 · M 8 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 13.6581 ms, submit through join 13.3263 ms.
DERIVED scaling factor 0.901973 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 1304.43 | 0.00 | 1304.43 |
| recur lanes large | 1076.23 | 0.00 | 1076.23 |
| stage1 routing | 1043.87 | 0.00 | 1043.87 |
| attention | 817.95 | 0.00 | 817.95 |
| ffn up | 1007.22 | 205.26 | 801.95 |
| index | 793.81 | 0.00 | 793.81 |
| combined projections | 1454.34 | 714.81 | 739.53 |
| expert down | 1515.82 | 911.97 | 603.85 |
| collapse | 556.26 | 0.00 | 556.26 |
| tile2d | 365.66 | 0.00 | 365.66 |
| host | 331.79 | 0.00 | 331.79 |
| expert up | 892.20 | 649.66 | 242.53 |
| norm3072 | 205.76 | 0.00 | 205.76 |
| open projections | 472.67 | 279.17 | 193.50 |
| latent down | 358.34 | 172.67 | 185.67 |
| attention output | 251.90 | 108.57 | 143.34 |
| ep | 134.25 | 0.00 | 134.25 |
| stage2 expert up | 370.75 | 260.32 | 110.43 |
| vocabulary | 420.14 | 330.91 | 89.23 |
| index projection | 86.88 | 15.51 | 71.37 |
| ffn down | 128.48 | 62.04 | 66.44 |
| group | 38.14 | 0.00 | 38.14 |
| embedding open | 31.24 | 0.00 | 31.24 |
