# Nano fast · idx1 · M 4 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 11.4886 ms, submit through join 11.2658 ms.
DERIVED scaling factor 0.892871 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1583.13 | 0.00 | 1583.13 |
| exchange mix | 926.26 | 0.00 | 926.26 |
| ffn up | 939.16 | 206.71 | 732.44 |
| stage1 routing | 682.94 | 0.00 | 682.94 |
| recur lanes large | 642.55 | 0.00 | 642.55 |
| collapse | 550.15 | 0.00 | 550.15 |
| combined projections | 1261.98 | 714.81 | 547.17 |
| attention | 475.40 | 0.00 | 475.40 |
| expert down | 998.09 | 534.66 | 463.43 |
| tile2d | 320.90 | 0.00 | 320.90 |
| host | 222.77 | 0.00 | 222.77 |
| expert up | 598.26 | 389.14 | 209.12 |
| norm3072 | 203.72 | 0.00 | 203.72 |
| open projections | 457.94 | 279.17 | 178.76 |
| latent down | 346.01 | 171.94 | 174.07 |
| attention output | 249.50 | 108.57 | 140.94 |
| ep | 130.75 | 0.00 | 130.75 |
| stage2 expert up | 246.97 | 147.52 | 99.45 |
| index projection | 86.18 | 15.51 | 70.67 |
| ffn down | 122.07 | 62.04 | 60.03 |
| vocabulary | 383.65 | 330.91 | 52.74 |
| group | 38.36 | 0.00 | 38.36 |
| embedding open | 21.86 | 0.00 | 21.86 |
