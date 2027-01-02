# Nano fast · controls · M 2 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 8.4791 ms, submit through join 8.1422 ms.
DERIVED scaling factor 0.883259 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 693.32 | 0.00 | 693.32 |
| ffn up | 803.59 | 205.38 | 598.21 |
| collapse | 509.39 | 0.00 | 509.39 |
| stage1 routing | 504.02 | 0.00 | 504.02 |
| combined projections | 1163.82 | 714.81 | 449.00 |
| attention | 445.59 | 0.00 | 445.59 |
| recur lanes large | 409.44 | 0.00 | 409.44 |
| host | 336.95 | 0.00 | 336.95 |
| tile2d | 282.82 | 0.00 | 282.82 |
| expert down | 612.59 | 330.30 | 282.30 |
| index | 206.86 | 0.00 | 206.86 |
| norm3072 | 204.53 | 0.00 | 204.53 |
| expert up | 411.25 | 236.87 | 174.37 |
| latent down | 319.28 | 171.94 | 147.34 |
| attention output | 240.67 | 108.57 | 132.10 |
| ep | 127.26 | 0.00 | 127.26 |
| open projections | 403.23 | 279.17 | 124.05 |
| stage2 expert up | 180.43 | 94.27 | 86.16 |
| index projection | 82.00 | 15.51 | 66.49 |
| ffn down | 117.44 | 62.04 | 55.40 |
| vocabulary | 374.82 | 330.91 | 43.91 |
| group | 35.12 | 0.00 | 35.12 |
| embedding open | 14.70 | 0.00 | 14.70 |
