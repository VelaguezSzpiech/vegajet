# Nano fast · idx1 · M 3 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 9.5004 ms, submit through join 9.0925 ms.
DERIVED scaling factor 0.898724 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 770.93 | 0.00 | 770.93 |
| ffn up | 904.55 | 206.11 | 698.44 |
| stage1 routing | 594.24 | 0.00 | 594.24 |
| combined projections | 1247.28 | 714.81 | 532.47 |
| recur lanes large | 527.41 | 0.00 | 527.41 |
| collapse | 514.79 | 0.00 | 514.79 |
| attention | 450.91 | 0.00 | 450.91 |
| host | 407.94 | 0.00 | 407.94 |
| expert down | 840.27 | 437.34 | 402.93 |
| tile2d | 315.09 | 0.00 | 315.09 |
| index | 212.71 | 0.00 | 212.71 |
| norm3072 | 206.24 | 0.00 | 206.24 |
| expert up | 501.52 | 313.06 | 188.46 |
| latent down | 333.64 | 171.94 | 161.70 |
| open projections | 424.23 | 279.17 | 145.06 |
| attention output | 244.78 | 108.57 | 136.21 |
| ep | 127.69 | 0.00 | 127.69 |
| stage2 expert up | 220.65 | 123.91 | 96.75 |
| index projection | 90.20 | 15.51 | 74.69 |
| vocabulary | 390.73 | 330.91 | 59.82 |
| ffn down | 120.72 | 62.04 | 58.68 |
| group | 36.38 | 0.00 | 36.38 |
| embedding open | 17.54 | 0.00 | 17.54 |
