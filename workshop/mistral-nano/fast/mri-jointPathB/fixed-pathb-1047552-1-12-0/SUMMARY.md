# Nano fast · jointPathB · M 12 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 14.9557 ms, submit through join 14.7614 ms.
DERIVED scaling factor 0.934321 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 2047.02 | 0.00 | 2047.02 |
| row mix | 1601.70 | 0.00 | 1601.70 |
| combined projections | 1678.58 | 714.81 | 963.76 |
| expert down | 1972.06 | 1096.00 | 876.06 |
| ffn up | 1046.90 | 204.66 | 842.25 |
| recur lanes large | 779.07 | 0.00 | 779.07 |
| stage1 routing | 419.01 | 0.00 | 419.01 |
| collapse | 398.84 | 0.00 | 398.84 |
| tile2d | 396.51 | 0.00 | 396.51 |
| full chunk | 393.61 | 0.00 | 393.61 |
| expert up | 1105.46 | 786.90 | 318.56 |
| latent down | 457.11 | 171.94 | 285.17 |
| open projections | 532.86 | 279.17 | 253.69 |
| norm3072 | 213.55 | 0.00 | 213.55 |
| host | 194.27 | 0.00 | 194.27 |
| attention output | 266.62 | 108.57 | 158.05 |
| collapse ep | 145.80 | 0.00 | 145.80 |
| vocabulary | 473.41 | 330.91 | 142.50 |
| stage2 expert up | 449.38 | 308.38 | 141.00 |
| ffn down | 139.20 | 62.04 | 77.16 |
| index projection | 91.91 | 15.51 | 76.40 |
| attention | 70.14 | 0.00 | 70.14 |
| embedding open | 44.98 | 0.00 | 44.98 |
| group | 37.65 | 0.00 | 37.65 |
