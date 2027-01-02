# Nano fast · idx1 · M 4 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 10.5332 ms, submit through join 10.1533 ms.
DERIVED scaling factor 0.905571 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 875.58 | 0.00 | 875.58 |
| stage1 routing | 687.18 | 0.00 | 687.18 |
| ffn up | 887.89 | 206.47 | 681.42 |
| recur lanes large | 649.00 | 0.00 | 649.00 |
| combined projections | 1279.93 | 714.81 | 565.12 |
| index | 557.36 | 0.00 | 557.36 |
| collapse | 530.38 | 0.00 | 530.38 |
| attention | 473.43 | 0.00 | 473.43 |
| expert down | 983.34 | 560.26 | 423.08 |
| host | 379.89 | 0.00 | 379.89 |
| tile2d | 316.62 | 0.00 | 316.62 |
| norm3072 | 205.27 | 0.00 | 205.27 |
| expert up | 609.88 | 404.87 | 205.02 |
| open projections | 464.23 | 279.17 | 185.06 |
| latent down | 345.02 | 172.18 | 172.84 |
| attention output | 247.08 | 108.57 | 138.51 |
| ep | 126.38 | 0.00 | 126.38 |
| stage2 expert up | 257.00 | 155.49 | 101.51 |
| index projection | 86.72 | 15.51 | 71.21 |
| ffn down | 123.05 | 62.04 | 61.01 |
| vocabulary | 390.12 | 330.91 | 59.21 |
| group | 37.38 | 0.00 | 37.38 |
| embedding open | 20.39 | 0.00 | 20.39 |
