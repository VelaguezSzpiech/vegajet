# Nano fast · idx2b · M 8 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 13.5881 ms, submit through join 13.3678 ms.
DERIVED scaling factor 0.911360 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 1323.81 | 0.00 | 1323.81 |
| recur lanes large | 1063.23 | 0.00 | 1063.23 |
| stage1 routing | 1050.03 | 0.00 | 1050.03 |
| attention | 825.62 | 0.00 | 825.62 |
| index | 794.82 | 0.00 | 794.82 |
| ffn up | 985.18 | 204.53 | 780.65 |
| combined projections | 1462.55 | 713.84 | 748.71 |
| expert down | 1514.90 | 912.75 | 602.15 |
| collapse | 540.51 | 0.00 | 540.51 |
| tile2d | 377.08 | 0.00 | 377.08 |
| expert up | 907.06 | 651.77 | 255.28 |
| host | 220.31 | 0.00 | 220.31 |
| norm3072 | 206.51 | 0.00 | 206.51 |
| latent down | 374.93 | 172.67 | 202.27 |
| open projections | 476.31 | 279.17 | 197.14 |
| attention output | 251.28 | 108.57 | 142.71 |
| ep | 131.31 | 0.00 | 131.31 |
| stage2 expert up | 376.90 | 261.65 | 115.25 |
| vocabulary | 424.33 | 330.91 | 93.42 |
| index projection | 85.70 | 15.51 | 70.19 |
| ffn down | 128.28 | 62.04 | 66.24 |
| group | 35.73 | 0.00 | 35.73 |
| embedding open | 31.68 | 0.00 | 31.68 |
