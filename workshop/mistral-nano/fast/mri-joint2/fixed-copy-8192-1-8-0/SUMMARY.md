# Nano fast · joint2 · M 8 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 12.8819 ms, submit through join 12.7049 ms.
DERIVED scaling factor 0.915498 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 1322.09 | 0.00 | 1322.09 |
| recur lanes large | 1108.57 | 0.00 | 1108.57 |
| stage1 routing | 1049.45 | 0.00 | 1049.45 |
| attention | 797.09 | 0.00 | 797.09 |
| ffn up | 965.70 | 204.53 | 761.17 |
| combined projections | 1447.87 | 713.84 | 734.02 |
| expert down | 1488.15 | 895.73 | 592.41 |
| collapse | 541.25 | 0.00 | 541.25 |
| tile2d | 368.43 | 0.00 | 368.43 |
| index | 247.11 | 0.00 | 247.11 |
| expert up | 877.28 | 637.23 | 240.05 |
| norm3072 | 210.45 | 0.00 | 210.45 |
| open projections | 465.84 | 279.17 | 186.67 |
| latent down | 356.30 | 172.67 | 183.63 |
| host | 176.96 | 0.00 | 176.96 |
| attention output | 254.02 | 108.57 | 145.45 |
| ep | 128.40 | 0.00 | 128.40 |
| stage2 expert up | 368.19 | 258.51 | 109.68 |
| vocabulary | 426.90 | 330.91 | 95.99 |
| index projection | 86.41 | 15.51 | 70.90 |
| ffn down | 127.68 | 62.04 | 65.64 |
| group | 35.92 | 0.00 | 35.92 |
| embedding open | 31.80 | 0.00 | 31.80 |
