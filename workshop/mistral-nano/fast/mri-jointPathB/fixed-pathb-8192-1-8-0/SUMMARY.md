# Nano fast · jointPathB · M 8 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 10.7616 ms, submit through join 10.5895 ms.
DERIVED scaling factor 0.909552 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 1350.30 | 0.00 | 1350.30 |
| combined projections | 1441.36 | 712.88 | 728.49 |
| ffn up | 838.73 | 206.23 | 632.50 |
| expert down | 1490.00 | 895.15 | 594.85 |
| recur lanes large | 530.75 | 0.00 | 530.75 |
| stage1 routing | 444.77 | 0.00 | 444.77 |
| tile2d | 372.61 | 0.00 | 372.61 |
| full chunk | 290.11 | 0.00 | 290.11 |
| index | 245.43 | 0.00 | 245.43 |
| expert up | 876.21 | 634.17 | 242.04 |
| norm3072 | 229.26 | 0.00 | 229.26 |
| collapse | 206.83 | 0.00 | 206.83 |
| latent down | 364.75 | 171.33 | 193.42 |
| host | 172.13 | 0.00 | 172.13 |
| attention output | 255.96 | 108.57 | 147.39 |
| collapse ep | 141.57 | 0.00 | 141.57 |
| open projections | 414.21 | 279.17 | 135.04 |
| stage2 expert up | 367.59 | 256.95 | 110.65 |
| vocabulary | 423.22 | 330.91 | 92.31 |
| ffn down | 130.38 | 62.04 | 68.34 |
| index projection | 83.79 | 15.51 | 68.28 |
| attention | 59.74 | 0.00 | 59.74 |
| embedding open | 31.87 | 0.00 | 31.87 |
