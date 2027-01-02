# Nano fast · idx2b · M 16 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 17.9837 ms, submit through join 17.7399 ms.
DERIVED scaling factor 0.929893 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| recur lanes large | 1985.95 | 0.00 | 1985.95 |
| row mix | 1887.65 | 0.00 | 1887.65 |
| stage1 routing | 1792.28 | 0.00 | 1792.28 |
| expert down | 2691.45 | 1441.95 | 1249.50 |
| ffn up | 1287.38 | 204.53 | 1082.85 |
| combined projections | 1785.66 | 714.81 | 1070.84 |
| collapse | 619.31 | 0.00 | 619.31 |
| full chunk | 471.90 | 0.00 | 471.90 |
| index | 399.56 | 0.00 | 399.56 |
| tile2d | 377.31 | 0.00 | 377.31 |
| expert up | 1376.84 | 1021.22 | 355.62 |
| latent down | 463.61 | 172.30 | 291.30 |
| host | 243.74 | 0.00 | 243.74 |
| open projections | 508.47 | 279.17 | 229.29 |
| norm3072 | 209.78 | 0.00 | 209.78 |
| vocabulary | 514.90 | 330.91 | 183.99 |
| attention output | 263.31 | 108.57 | 154.74 |
| stage2 expert up | 571.51 | 420.73 | 150.78 |
| ep | 138.44 | 0.00 | 138.44 |
| ffn down | 149.04 | 62.04 | 87.00 |
| index projection | 85.48 | 15.51 | 69.97 |
| attention | 67.62 | 0.00 | 67.62 |
| embedding open | 55.61 | 0.00 | 55.61 |
| group | 36.90 | 0.00 | 36.90 |
