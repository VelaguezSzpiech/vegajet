# Nano fast · joint2 · M 8 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 13.2610 ms, submit through join 13.0914 ms.
DERIVED scaling factor 0.903146 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 1331.15 | 0.00 | 1331.15 |
| combined projections | 1820.09 | 714.81 | 1105.28 |
| stage1 routing | 1091.61 | 0.00 | 1091.61 |
| recur lanes large | 1035.41 | 0.00 | 1035.41 |
| ffn up | 1215.55 | 204.53 | 1011.02 |
| attention | 786.46 | 0.00 | 786.46 |
| expert down | 1469.94 | 895.73 | 574.20 |
| tile2d | 358.07 | 0.00 | 358.07 |
| open projections | 601.13 | 279.17 | 321.96 |
| collapse | 270.04 | 0.00 | 270.04 |
| index | 243.70 | 0.00 | 243.70 |
| expert up | 866.55 | 637.23 | 229.32 |
| norm3072 | 225.03 | 0.00 | 225.03 |
| latent down | 348.64 | 173.03 | 175.61 |
| host | 169.58 | 0.00 | 169.58 |
| attention output | 253.36 | 108.57 | 144.79 |
| ep | 129.67 | 0.00 | 129.67 |
| stage2 expert up | 361.86 | 258.51 | 103.35 |
| index projection | 112.26 | 15.51 | 96.75 |
| vocabulary | 420.00 | 330.91 | 89.09 |
| ffn down | 119.47 | 62.04 | 57.43 |
| embedding open | 31.41 | 0.00 | 31.41 |
