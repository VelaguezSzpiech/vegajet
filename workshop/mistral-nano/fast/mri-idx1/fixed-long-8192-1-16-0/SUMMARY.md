# Nano fast · idx1 · M 16 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 18.0922 ms, submit through join 17.7489 ms.
DERIVED scaling factor 0.929369 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| recur lanes large | 2001.86 | 0.00 | 2001.86 |
| row mix | 1884.80 | 0.00 | 1884.80 |
| stage1 routing | 1805.58 | 0.00 | 1805.58 |
| expert down | 2680.60 | 1441.95 | 1238.65 |
| ffn up | 1303.09 | 204.53 | 1098.55 |
| combined projections | 1781.86 | 714.81 | 1067.05 |
| collapse | 636.25 | 0.00 | 636.25 |
| full chunk | 471.26 | 0.00 | 471.26 |
| index | 405.87 | 0.00 | 405.87 |
| tile2d | 361.86 | 0.00 | 361.86 |
| expert up | 1367.66 | 1021.22 | 346.44 |
| host | 343.24 | 0.00 | 343.24 |
| latent down | 454.54 | 172.55 | 281.99 |
| open projections | 508.74 | 279.17 | 229.56 |
| norm3072 | 210.78 | 0.00 | 210.78 |
| vocabulary | 505.69 | 330.91 | 174.77 |
| attention output | 270.97 | 108.57 | 162.40 |
| stage2 expert up | 566.92 | 420.73 | 146.18 |
| ep | 137.99 | 0.00 | 137.99 |
| ffn down | 147.81 | 62.04 | 85.77 |
| index projection | 85.58 | 15.51 | 70.07 |
| attention | 67.29 | 0.00 | 67.29 |
| embedding open | 54.72 | 0.00 | 54.72 |
| group | 37.25 | 0.00 | 37.25 |
