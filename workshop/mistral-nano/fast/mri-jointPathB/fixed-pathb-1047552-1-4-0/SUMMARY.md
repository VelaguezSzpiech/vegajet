# Nano fast · jointPathB · M 4 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 9.5683 ms, submit through join 9.4177 ms.
DERIVED scaling factor 0.899591 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1001.45 | 0.00 | 1001.45 |
| exchange mix | 912.56 | 0.00 | 912.56 |
| ffn up | 802.08 | 205.99 | 596.09 |
| combined projections | 1242.18 | 714.81 | 527.37 |
| attention | 486.91 | 0.00 | 486.91 |
| expert down | 926.36 | 521.74 | 404.62 |
| stage1 routing | 396.00 | 0.00 | 396.00 |
| expert up | 769.21 | 373.46 | 395.75 |
| recur lanes large | 359.09 | 0.00 | 359.09 |
| norm3072 | 219.84 | 0.00 | 219.84 |
| latent down | 347.82 | 172.06 | 175.76 |
| collapse | 165.75 | 0.00 | 165.75 |
| fold down | 153.87 | 0.00 | 153.87 |
| host | 150.54 | 0.00 | 150.54 |
| attention output | 246.92 | 108.57 | 138.35 |
| collapse ep | 120.10 | 0.00 | 120.10 |
| open projections | 390.53 | 279.17 | 111.36 |
| stage2 expert up | 247.90 | 147.01 | 100.89 |
| index projection | 89.14 | 15.51 | 73.63 |
| vocabulary | 388.28 | 330.91 | 57.36 |
| ffn down | 115.83 | 62.04 | 53.79 |
| embedding open | 20.77 | 0.00 | 20.77 |
| ep | 15.16 | 0.00 | 15.16 |
