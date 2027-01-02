# Nano fast · idx2b · M 24 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 24.1012 ms, submit through join 23.8537 ms.
DERIVED scaling factor 0.938948 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| recur lanes large | 2976.43 | 0.00 | 2976.43 |
| row mix | 2612.38 | 0.00 | 2612.38 |
| stage1 routing | 2578.20 | 0.00 | 2578.20 |
| expert down | 3766.95 | 1790.87 | 1976.08 |
| combined projections | 2600.81 | 714.81 | 1886.00 |
| ffn up | 1590.84 | 204.53 | 1386.31 |
| collapse | 830.56 | 0.00 | 830.56 |
| expert up | 1902.53 | 1272.12 | 630.41 |
| full chunk | 594.39 | 0.00 | 594.39 |
| index | 425.12 | 0.00 | 425.12 |
| tile2d | 372.88 | 0.00 | 372.88 |
| open projections | 607.57 | 279.17 | 328.40 |
| latent down | 495.43 | 171.94 | 323.49 |
| vocabulary | 598.07 | 330.91 | 267.16 |
| stage2 expert up | 774.86 | 518.75 | 256.11 |
| host | 247.48 | 0.00 | 247.48 |
| norm3072 | 217.72 | 0.00 | 217.72 |
| attention output | 290.81 | 108.57 | 182.24 |
| ep | 138.78 | 0.00 | 138.78 |
| ffn down | 179.53 | 62.04 | 117.49 |
| attention | 89.01 | 0.00 | 89.01 |
| index projection | 95.74 | 15.51 | 80.23 |
| embedding open | 79.51 | 0.00 | 79.51 |
| group | 35.60 | 0.00 | 35.60 |
