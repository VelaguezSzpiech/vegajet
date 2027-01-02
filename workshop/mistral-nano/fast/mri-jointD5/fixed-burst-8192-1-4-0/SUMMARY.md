# Nano fast · jointD5 · M 4 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 9.7230 ms, submit through join 9.5276 ms.
DERIVED scaling factor 0.895176 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 919.04 | 0.00 | 919.04 |
| stage1 routing | 714.41 | 0.00 | 714.41 |
| ffn up | 899.99 | 204.78 | 695.21 |
| recur lanes large | 565.21 | 0.00 | 565.21 |
| combined projections | 1213.74 | 714.81 | 498.93 |
| attention | 461.93 | 0.00 | 461.93 |
| collapse | 445.77 | 0.00 | 445.77 |
| expert down | 935.35 | 544.69 | 390.66 |
| tile2d | 312.39 | 0.00 | 312.39 |
| index | 216.12 | 0.00 | 216.12 |
| norm3072 | 214.21 | 0.00 | 214.21 |
| expert up | 584.41 | 388.08 | 196.33 |
| host | 195.37 | 0.00 | 195.37 |
| open projections | 458.28 | 279.17 | 179.11 |
| latent down | 339.99 | 172.42 | 167.56 |
| attention output | 249.71 | 108.57 | 141.14 |
| ep | 128.55 | 0.00 | 128.55 |
| stage2 expert up | 256.62 | 156.20 | 100.42 |
| index projection | 84.00 | 15.51 | 68.49 |
| ffn down | 120.56 | 62.04 | 58.52 |
| vocabulary | 386.82 | 330.91 | 55.91 |
| embedding open | 20.49 | 0.00 | 20.49 |
