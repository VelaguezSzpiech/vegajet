# Nano fast · idx2b · M 6 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 11.9208 ms, submit through join 11.7300 ms.
DERIVED scaling factor 0.904919 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 1120.15 | 0.00 | 1120.15 |
| stage1 routing | 872.70 | 0.00 | 872.70 |
| recur lanes large | 867.35 | 0.00 | 867.35 |
| ffn up | 993.64 | 205.14 | 788.50 |
| combined projections | 1403.64 | 709.00 | 694.64 |
| index | 645.06 | 0.00 | 645.06 |
| collapse | 542.41 | 0.00 | 542.41 |
| expert down | 1242.35 | 728.17 | 514.18 |
| attention | 496.40 | 0.00 | 496.40 |
| tile2d | 355.85 | 0.00 | 355.85 |
| expert up | 753.36 | 524.28 | 229.08 |
| norm3072 | 206.07 | 0.00 | 206.07 |
| open projections | 476.64 | 279.17 | 197.46 |
| latent down | 368.63 | 172.55 | 196.08 |
| host | 190.72 | 0.00 | 190.72 |
| attention output | 251.64 | 108.57 | 143.07 |
| ep | 131.47 | 0.00 | 131.47 |
| stage2 expert up | 316.54 | 205.81 | 110.73 |
| vocabulary | 408.66 | 330.91 | 77.75 |
| index projection | 91.76 | 15.51 | 76.25 |
| ffn down | 122.89 | 62.04 | 60.85 |
| group | 36.70 | 0.00 | 36.70 |
| embedding open | 26.13 | 0.00 | 26.13 |
