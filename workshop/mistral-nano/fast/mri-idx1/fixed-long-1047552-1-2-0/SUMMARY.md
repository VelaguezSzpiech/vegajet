# Nano fast · idx1 · M 2 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 9.3229 ms, submit through join 9.1175 ms.
DERIVED scaling factor 0.886634 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1107.48 | 0.00 | 1107.48 |
| exchange mix | 738.81 | 0.00 | 738.81 |
| ffn up | 812.62 | 205.87 | 606.75 |
| collapse | 517.44 | 0.00 | 517.44 |
| stage1 routing | 503.08 | 0.00 | 503.08 |
| attention | 461.01 | 0.00 | 461.01 |
| combined projections | 1157.48 | 710.94 | 446.55 |
| recur lanes large | 416.22 | 0.00 | 416.22 |
| tile2d | 286.03 | 0.00 | 286.03 |
| expert down | 571.03 | 317.82 | 253.21 |
| host | 205.42 | 0.00 | 205.42 |
| norm3072 | 204.74 | 0.00 | 204.74 |
| expert up | 417.00 | 231.37 | 185.63 |
| latent down | 342.24 | 172.06 | 170.18 |
| attention output | 240.67 | 108.57 | 132.10 |
| ep | 129.13 | 0.00 | 129.13 |
| open projections | 405.40 | 279.17 | 126.23 |
| stage2 expert up | 179.06 | 88.25 | 90.82 |
| index projection | 85.97 | 15.51 | 70.46 |
| ffn down | 117.71 | 62.04 | 55.67 |
| vocabulary | 374.44 | 330.91 | 43.53 |
| group | 35.36 | 0.00 | 35.36 |
| embedding open | 14.58 | 0.00 | 14.58 |
