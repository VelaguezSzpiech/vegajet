# Nano fast · idx1 · M 12 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 15.3900 ms, submit through join 14.9753 ms.
DERIVED scaling factor 0.916622 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| row mix | 1532.41 | 0.00 | 1532.41 |
| recur lanes large | 1524.23 | 0.00 | 1524.23 |
| stage1 routing | 1419.04 | 0.00 | 1419.04 |
| combined projections | 1661.10 | 714.81 | 946.29 |
| ffn up | 1144.02 | 204.53 | 939.48 |
| expert down | 2063.24 | 1221.57 | 841.67 |
| collapse | 575.93 | 0.00 | 575.93 |
| host | 414.69 | 0.00 | 414.69 |
| tile2d | 386.96 | 0.00 | 386.96 |
| full chunk | 367.64 | 0.00 | 367.64 |
| expert up | 1156.01 | 867.19 | 288.82 |
| index | 270.00 | 0.00 | 270.00 |
| latent down | 439.36 | 171.21 | 268.14 |
| open projections | 526.32 | 279.17 | 247.15 |
| norm3072 | 206.83 | 0.00 | 206.83 |
| attention output | 263.66 | 108.57 | 155.09 |
| vocabulary | 466.30 | 330.91 | 135.39 |
| ep | 127.01 | 0.00 | 127.01 |
| stage2 expert up | 478.48 | 355.11 | 123.36 |
| ffn down | 137.05 | 62.04 | 75.01 |
| index projection | 87.92 | 15.51 | 72.41 |
| attention | 60.86 | 0.00 | 60.86 |
| embedding open | 43.59 | 0.00 | 43.59 |
| group | 37.32 | 0.00 | 37.32 |
