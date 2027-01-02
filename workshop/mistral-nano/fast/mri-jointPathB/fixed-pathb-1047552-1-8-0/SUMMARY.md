# Nano fast · jointPathB · M 8 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 11.9180 ms, submit through join 11.7578 ms.
DERIVED scaling factor 0.912619 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1449.96 | 0.00 | 1449.96 |
| exchange mix | 1334.98 | 0.00 | 1334.98 |
| combined projections | 1444.68 | 713.84 | 730.83 |
| ffn up | 828.99 | 206.23 | 622.76 |
| expert down | 1474.37 | 865.78 | 608.59 |
| recur lanes large | 532.51 | 0.00 | 532.51 |
| stage1 routing | 444.52 | 0.00 | 444.52 |
| tile2d | 371.68 | 0.00 | 371.68 |
| full chunk | 303.67 | 0.00 | 303.67 |
| expert up | 870.48 | 615.83 | 254.65 |
| norm3072 | 229.59 | 0.00 | 229.59 |
| collapse | 205.70 | 0.00 | 205.70 |
| latent down | 367.79 | 171.58 | 196.21 |
| host | 160.28 | 0.00 | 160.28 |
| attention output | 253.15 | 108.57 | 144.58 |
| collapse ep | 139.86 | 0.00 | 139.86 |
| open projections | 414.24 | 279.17 | 135.07 |
| stage2 expert up | 360.27 | 243.27 | 117.00 |
| vocabulary | 424.94 | 330.91 | 94.03 |
| index projection | 84.05 | 15.51 | 68.54 |
| ffn down | 129.43 | 62.04 | 67.39 |
| attention | 60.48 | 0.00 | 60.48 |
| embedding open | 32.45 | 0.00 | 32.45 |
