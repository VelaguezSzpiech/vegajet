# Nano fast · jointD5 · M 8 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 13.9339 ms, submit through join 13.7166 ms.
DERIVED scaling factor 0.914849 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1829.84 | 0.00 | 1829.84 |
| exchange mix | 1313.44 | 0.00 | 1313.44 |
| stage1 routing | 1105.89 | 0.00 | 1105.89 |
| recur lanes large | 1017.14 | 0.00 | 1017.14 |
| ffn up | 959.70 | 204.53 | 755.17 |
| combined projections | 1436.00 | 714.81 | 721.18 |
| expert down | 1505.68 | 896.33 | 609.36 |
| collapse | 446.69 | 0.00 | 446.69 |
| tile2d | 369.98 | 0.00 | 369.98 |
| full chunk | 300.01 | 0.00 | 300.01 |
| expert up | 881.91 | 639.94 | 241.97 |
| norm3072 | 222.39 | 0.00 | 222.39 |
| host | 217.29 | 0.00 | 217.29 |
| latent down | 371.00 | 171.94 | 199.06 |
| open projections | 475.51 | 279.17 | 196.34 |
| attention output | 249.91 | 108.57 | 141.34 |
| ep | 129.34 | 0.00 | 129.34 |
| stage2 expert up | 367.74 | 257.04 | 110.70 |
| vocabulary | 430.06 | 330.91 | 99.15 |
| index projection | 85.97 | 15.51 | 70.46 |
| ffn down | 126.68 | 62.04 | 64.64 |
| attention | 59.76 | 0.00 | 59.76 |
| embedding open | 31.96 | 0.00 | 31.96 |
