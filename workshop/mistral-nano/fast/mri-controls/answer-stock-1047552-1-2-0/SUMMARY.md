# Nano fast · controls · M 2 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 10.8873 ms, submit through join 10.6524 ms.
DERIVED scaling factor 0.886242 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 2513.10 | 0.00 | 2513.10 |
| exchange mix | 738.38 | 0.00 | 738.38 |
| ffn up | 822.68 | 206.23 | 616.45 |
| collapse | 537.88 | 0.00 | 537.88 |
| stage1 routing | 516.86 | 0.00 | 516.86 |
| attention | 458.79 | 0.00 | 458.79 |
| combined projections | 1160.48 | 712.88 | 447.61 |
| recur lanes large | 412.63 | 0.00 | 412.63 |
| expert down | 642.74 | 318.57 | 324.17 |
| tile2d | 288.03 | 0.00 | 288.03 |
| host | 234.86 | 0.00 | 234.86 |
| norm3072 | 208.44 | 0.00 | 208.44 |
| expert up | 418.70 | 231.12 | 187.58 |
| latent down | 334.54 | 172.55 | 161.99 |
| attention output | 247.44 | 108.57 | 138.87 |
| ep | 134.39 | 0.00 | 134.39 |
| open projections | 406.75 | 279.17 | 127.58 |
| stage2 expert up | 178.31 | 87.70 | 90.62 |
| index projection | 85.72 | 15.51 | 70.21 |
| ffn down | 117.62 | 62.04 | 55.58 |
| vocabulary | 375.84 | 330.91 | 44.92 |
| group | 37.19 | 0.00 | 37.19 |
| embedding open | 15.92 | 0.00 | 15.92 |
