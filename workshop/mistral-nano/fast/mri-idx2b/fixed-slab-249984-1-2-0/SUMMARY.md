# Nano fast · idx2b · M 2 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 8.5605 ms, submit through join 8.3158 ms.
DERIVED scaling factor 0.887579 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 694.83 | 0.00 | 694.83 |
| ffn up | 808.76 | 205.62 | 603.14 |
| collapse | 510.50 | 0.00 | 510.50 |
| stage1 routing | 504.29 | 0.00 | 504.29 |
| attention | 450.22 | 0.00 | 450.22 |
| combined projections | 1161.24 | 711.91 | 449.33 |
| recur lanes large | 420.85 | 0.00 | 420.85 |
| index | 366.53 | 0.00 | 366.53 |
| tile2d | 285.09 | 0.00 | 285.09 |
| expert down | 587.04 | 323.34 | 263.71 |
| host | 244.68 | 0.00 | 244.68 |
| norm3072 | 205.42 | 0.00 | 205.42 |
| expert up | 414.71 | 233.43 | 181.28 |
| latent down | 327.20 | 171.94 | 155.26 |
| attention output | 242.03 | 108.57 | 133.46 |
| ep | 127.21 | 0.00 | 127.21 |
| open projections | 402.07 | 279.17 | 122.90 |
| stage2 expert up | 181.10 | 91.07 | 90.03 |
| index projection | 83.54 | 15.51 | 68.03 |
| ffn down | 118.62 | 62.04 | 56.58 |
| vocabulary | 374.35 | 330.91 | 43.43 |
| group | 35.54 | 0.00 | 35.54 |
| embedding open | 14.70 | 0.00 | 14.70 |
