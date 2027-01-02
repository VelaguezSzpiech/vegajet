# Nano fast · idx1 · M 20 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 22.3032 ms, submit through join 21.9915 ms.
DERIVED scaling factor 0.932350 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| recur lanes large | 2477.59 | 0.00 | 2477.59 |
| row mix | 2177.52 | 0.00 | 2177.52 |
| stage1 routing | 2177.34 | 0.00 | 2177.34 |
| expert down | 3278.82 | 1634.56 | 1644.25 |
| combined projections | 2200.68 | 714.81 | 1485.87 |
| ffn up | 1593.20 | 205.14 | 1388.06 |
| index | 1268.18 | 0.00 | 1268.18 |
| collapse | 911.17 | 0.00 | 911.17 |
| full chunk | 541.32 | 0.00 | 541.32 |
| expert up | 1694.23 | 1156.36 | 537.87 |
| tile2d | 362.24 | 0.00 | 362.24 |
| host | 311.74 | 0.00 | 311.74 |
| latent down | 462.63 | 171.70 | 290.94 |
| open projections | 541.81 | 279.17 | 262.63 |
| stage2 expert up | 702.40 | 478.21 | 224.19 |
| vocabulary | 547.74 | 330.91 | 216.82 |
| norm3072 | 214.81 | 0.00 | 214.81 |
| attention output | 269.11 | 108.57 | 160.55 |
| ep | 130.38 | 0.00 | 130.38 |
| ffn down | 158.09 | 62.04 | 96.05 |
| attention | 85.59 | 0.00 | 85.59 |
| index projection | 93.16 | 15.51 | 77.65 |
| embedding open | 66.79 | 0.00 | 66.79 |
| group | 36.66 | 0.00 | 36.66 |
