# Nano fast · idx1 · M 16 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 21.0425 ms, submit through join 20.7961 ms.
DERIVED scaling factor 0.935437 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 3309.54 | 0.00 | 3309.54 |
| recur lanes large | 2015.94 | 0.00 | 2015.94 |
| row mix | 1901.82 | 0.00 | 1901.82 |
| stage1 routing | 1816.92 | 0.00 | 1816.92 |
| expert down | 2709.92 | 1433.97 | 1275.96 |
| ffn up | 1298.76 | 204.66 | 1094.11 |
| combined projections | 1791.51 | 714.81 | 1076.70 |
| collapse | 627.72 | 0.00 | 627.72 |
| full chunk | 497.69 | 0.00 | 497.69 |
| tile2d | 363.74 | 0.00 | 363.74 |
| expert up | 1383.47 | 1021.70 | 361.77 |
| latent down | 462.78 | 172.30 | 290.48 |
| host | 246.34 | 0.00 | 246.34 |
| open projections | 511.72 | 279.17 | 232.55 |
| norm3072 | 212.16 | 0.00 | 212.16 |
| vocabulary | 516.47 | 330.91 | 185.56 |
| attention output | 266.30 | 108.57 | 157.73 |
| stage2 expert up | 565.98 | 412.26 | 153.71 |
| ep | 135.41 | 0.00 | 135.41 |
| ffn down | 148.88 | 62.04 | 86.85 |
| attention | 81.20 | 0.00 | 81.20 |
| index projection | 86.17 | 15.51 | 70.66 |
| embedding open | 55.15 | 0.00 | 55.15 |
| group | 36.86 | 0.00 | 36.86 |
