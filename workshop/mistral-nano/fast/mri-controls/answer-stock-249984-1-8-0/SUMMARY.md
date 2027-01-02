# Nano fast · controls · M 8 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 13.6231 ms, submit through join 13.3348 ms.
DERIVED scaling factor 0.907429 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 1342.78 | 0.00 | 1342.78 |
| recur lanes large | 1048.77 | 0.00 | 1048.77 |
| stage1 routing | 1042.20 | 0.00 | 1042.20 |
| attention | 821.22 | 0.00 | 821.22 |
| index | 797.12 | 0.00 | 797.12 |
| ffn up | 959.08 | 205.02 | 754.06 |
| combined projections | 1464.63 | 714.81 | 749.81 |
| expert down | 1520.56 | 913.43 | 607.13 |
| collapse | 539.19 | 0.00 | 539.19 |
| tile2d | 374.99 | 0.00 | 374.99 |
| host | 288.25 | 0.00 | 288.25 |
| expert up | 904.82 | 651.77 | 253.04 |
| norm3072 | 200.03 | 0.00 | 200.03 |
| latent down | 371.57 | 171.94 | 199.63 |
| open projections | 475.13 | 279.17 | 195.96 |
| attention output | 250.20 | 108.57 | 141.63 |
| ep | 132.27 | 0.00 | 132.27 |
| stage2 expert up | 377.45 | 261.65 | 115.80 |
| vocabulary | 432.01 | 330.91 | 101.10 |
| index projection | 85.77 | 15.51 | 70.26 |
| ffn down | 127.08 | 62.04 | 65.04 |
| group | 36.33 | 0.00 | 36.33 |
| embedding open | 31.65 | 0.00 | 31.65 |
