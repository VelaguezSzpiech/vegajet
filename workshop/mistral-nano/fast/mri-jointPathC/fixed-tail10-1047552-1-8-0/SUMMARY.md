# Nano fast · jointPathC · M 8 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 11.3814 ms, submit through join 11.2164 ms.
DERIVED scaling factor 0.906302 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1442.23 | 0.00 | 1442.23 |
| row mix i8 | 1016.71 | 0.00 | 1016.71 |
| ffn up | 919.13 | 205.02 | 714.12 |
| combined projections | 1427.00 | 713.84 | 713.16 |
| recur lanes large | 530.04 | 0.00 | 530.04 |
| stage1 routing | 478.91 | 0.00 | 478.91 |
| expert down | 1280.69 | 863.44 | 417.25 |
| tile2d | 377.15 | 0.00 | 377.15 |
| full chunk | 301.04 | 0.00 | 301.04 |
| norm3072 | 240.18 | 0.00 | 240.18 |
| collapse | 201.25 | 0.00 | 201.25 |
| latent down | 372.45 | 172.79 | 199.67 |
| host | 165.04 | 0.00 | 165.04 |
| expert up | 772.69 | 619.75 | 152.94 |
| attention output | 250.63 | 108.57 | 142.07 |
| collapse ep | 137.65 | 0.00 | 137.65 |
| open projections | 411.11 | 279.17 | 131.94 |
| vocabulary | 425.48 | 330.91 | 94.56 |
| stage2 expert up | 327.61 | 243.69 | 83.92 |
| index projection | 82.82 | 15.51 | 67.31 |
| ffn down | 128.37 | 62.04 | 66.33 |
| attention | 60.34 | 0.00 | 60.34 |
| embedding open | 32.88 | 0.00 | 32.88 |
