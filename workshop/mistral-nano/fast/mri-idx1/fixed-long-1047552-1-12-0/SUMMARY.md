# Nano fast · idx1 · M 12 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 17.9368 ms, submit through join 17.6835 ms.
DERIVED scaling factor 0.921131 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 2811.81 | 0.00 | 2811.81 |
| row mix | 1547.24 | 0.00 | 1547.24 |
| recur lanes large | 1532.80 | 0.00 | 1532.80 |
| stage1 routing | 1427.97 | 0.00 | 1427.97 |
| ffn up | 1203.14 | 204.78 | 998.37 |
| combined projections | 1662.57 | 714.81 | 947.75 |
| expert down | 2080.06 | 1215.79 | 864.27 |
| collapse | 578.51 | 0.00 | 578.51 |
| tile2d | 388.42 | 0.00 | 388.42 |
| full chunk | 384.44 | 0.00 | 384.44 |
| expert up | 1167.04 | 867.35 | 299.68 |
| latent down | 448.89 | 171.33 | 277.55 |
| host | 253.32 | 0.00 | 253.32 |
| open projections | 521.80 | 279.17 | 242.63 |
| norm3072 | 208.25 | 0.00 | 208.25 |
| attention output | 263.15 | 108.57 | 154.58 |
| vocabulary | 479.80 | 330.91 | 148.89 |
| ep | 127.93 | 0.00 | 127.93 |
| stage2 expert up | 474.68 | 347.46 | 127.22 |
| ffn down | 137.95 | 62.04 | 75.91 |
| index projection | 88.43 | 15.51 | 72.92 |
| attention | 68.31 | 0.00 | 68.31 |
| embedding open | 43.00 | 0.00 | 43.00 |
| group | 37.32 | 0.00 | 37.32 |
