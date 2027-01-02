# Nano fast · jointPathC · M 8 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 11.0825 ms, submit through join 10.8995 ms.
DERIVED scaling factor 0.905969 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1104.30 | 0.00 | 1104.30 |
| row mix i8 | 1010.93 | 0.00 | 1010.93 |
| ffn up | 927.37 | 205.02 | 722.36 |
| combined projections | 1430.96 | 713.84 | 717.12 |
| recur lanes large | 531.83 | 0.00 | 531.83 |
| stage1 routing | 478.90 | 0.00 | 478.90 |
| expert down | 1296.12 | 901.43 | 394.68 |
| tile2d | 377.15 | 0.00 | 377.15 |
| full chunk | 296.99 | 0.00 | 296.99 |
| norm3072 | 241.25 | 0.00 | 241.25 |
| collapse | 201.15 | 0.00 | 201.15 |
| latent down | 369.78 | 172.91 | 196.87 |
| host | 182.99 | 0.00 | 182.99 |
| attention output | 251.36 | 108.57 | 142.80 |
| expert up | 783.94 | 643.14 | 140.80 |
| collapse ep | 137.95 | 0.00 | 137.95 |
| open projections | 410.78 | 279.17 | 131.60 |
| vocabulary | 421.37 | 330.91 | 90.46 |
| index projection | 83.07 | 15.51 | 67.56 |
| stage2 expert up | 325.56 | 258.29 | 67.27 |
| ffn down | 127.63 | 62.04 | 65.59 |
| attention | 59.02 | 0.00 | 59.02 |
| embedding open | 32.05 | 0.00 | 32.05 |
