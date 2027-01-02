# Nano fast · idx1 · M 20 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 24.7379 ms, submit through join 24.4877 ms.
DERIVED scaling factor 0.940951 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 3729.93 | 0.00 | 3729.93 |
| recur lanes large | 2500.64 | 0.00 | 2500.64 |
| row mix | 2215.00 | 0.00 | 2215.00 |
| stage1 routing | 2195.99 | 0.00 | 2195.99 |
| expert down | 3250.95 | 1592.23 | 1658.72 |
| combined projections | 2216.77 | 714.81 | 1501.95 |
| ffn up | 1529.91 | 205.50 | 1324.41 |
| collapse | 920.63 | 0.00 | 920.63 |
| expert up | 1693.37 | 1135.68 | 557.70 |
| full chunk | 550.68 | 0.00 | 550.68 |
| tile2d | 365.77 | 0.00 | 365.77 |
| latent down | 467.77 | 171.94 | 295.83 |
| open projections | 545.26 | 279.17 | 266.09 |
| host | 250.29 | 0.00 | 250.29 |
| stage2 expert up | 687.80 | 456.55 | 231.25 |
| vocabulary | 553.13 | 330.91 | 222.22 |
| norm3072 | 216.95 | 0.00 | 216.95 |
| attention output | 272.50 | 108.57 | 163.93 |
| ep | 132.07 | 0.00 | 132.07 |
| ffn down | 156.72 | 62.04 | 94.69 |
| attention | 86.27 | 0.00 | 86.27 |
| index projection | 94.66 | 15.51 | 79.15 |
| embedding open | 67.75 | 0.00 | 67.75 |
| group | 37.15 | 0.00 | 37.15 |
