# Nano fast · controls · M 16 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 17.9430 ms, submit through join 17.6805 ms.
DERIVED scaling factor 0.932631 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| recur lanes large | 1978.22 | 0.00 | 1978.22 |
| row mix | 1881.60 | 0.00 | 1881.60 |
| stage1 routing | 1772.00 | 0.00 | 1772.00 |
| expert down | 2699.63 | 1441.95 | 1257.69 |
| combined projections | 1790.73 | 714.81 | 1075.91 |
| ffn up | 1267.60 | 204.66 | 1062.94 |
| collapse | 610.58 | 0.00 | 610.58 |
| full chunk | 472.28 | 0.00 | 472.28 |
| index | 405.17 | 0.00 | 405.17 |
| tile2d | 362.83 | 0.00 | 362.83 |
| expert up | 1383.80 | 1021.22 | 362.59 |
| latent down | 465.57 | 171.82 | 293.75 |
| host | 262.53 | 0.00 | 262.53 |
| open projections | 508.96 | 279.17 | 229.78 |
| norm3072 | 199.47 | 0.00 | 199.47 |
| vocabulary | 514.55 | 330.91 | 183.64 |
| attention output | 267.25 | 108.57 | 158.69 |
| stage2 expert up | 573.94 | 420.73 | 153.21 |
| ep | 134.41 | 0.00 | 134.41 |
| ffn down | 148.40 | 62.04 | 86.36 |
| index projection | 84.83 | 15.51 | 69.32 |
| attention | 66.59 | 0.00 | 66.59 |
| embedding open | 55.14 | 0.00 | 55.14 |
| group | 36.89 | 0.00 | 36.89 |
