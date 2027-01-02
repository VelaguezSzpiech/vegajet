# Nano fast · joint2 · M 8 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 14.9045 ms, submit through join 14.7264 ms.
DERIVED scaling factor 0.905536 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1803.51 | 0.00 | 1803.51 |
| exchange mix | 1323.64 | 0.00 | 1323.64 |
| combined projections | 1827.64 | 714.81 | 1112.82 |
| stage1 routing | 1095.01 | 0.00 | 1095.01 |
| recur lanes large | 1037.97 | 0.00 | 1037.97 |
| ffn up | 1222.38 | 204.53 | 1017.84 |
| attention | 815.73 | 0.00 | 815.73 |
| expert down | 1483.96 | 895.68 | 588.27 |
| tile2d | 361.65 | 0.00 | 361.65 |
| open projections | 601.41 | 279.17 | 322.23 |
| collapse | 269.38 | 0.00 | 269.38 |
| expert up | 874.17 | 639.24 | 234.93 |
| norm3072 | 226.19 | 0.00 | 226.19 |
| latent down | 354.15 | 172.79 | 181.36 |
| host | 178.05 | 0.00 | 178.05 |
| attention output | 253.80 | 108.57 | 145.24 |
| ep | 130.28 | 0.00 | 130.28 |
| stage2 expert up | 362.66 | 257.04 | 105.62 |
| index projection | 111.97 | 15.51 | 96.46 |
| vocabulary | 420.69 | 330.91 | 89.77 |
| ffn down | 118.81 | 62.04 | 56.77 |
| embedding open | 31.40 | 0.00 | 31.40 |
