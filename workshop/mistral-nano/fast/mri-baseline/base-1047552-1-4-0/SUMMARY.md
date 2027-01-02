# Nano fast · baseline · M 4 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 13.0801 ms, submit through join 12.7774 ms.
DERIVED scaling factor 0.916578 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 3035.60 | 0.00 | 3035.60 |
| combined projections | 2456.69 | 1166.29 | 1290.40 |
| exchange mix | 916.54 | 0.00 | 916.54 |
| stage1 routing | 699.13 | 0.00 | 699.13 |
| ffn up | 814.84 | 143.71 | 671.13 |
| recur lanes large | 632.22 | 0.00 | 632.22 |
| attention | 488.72 | 0.00 | 488.72 |
| expert down | 1016.45 | 536.27 | 480.18 |
| expert up | 831.41 | 388.22 | 443.19 |
| collapse | 308.23 | 0.00 | 308.23 |
| host | 302.71 | 0.00 | 302.71 |
| norm3072 | 208.28 | 0.00 | 208.28 |
| open projections | 392.00 | 186.12 | 205.89 |
| ep | 131.40 | 0.00 | 131.40 |
| stage2 expert up | 251.44 | 147.52 | 103.92 |
| attention output | 138.84 | 62.04 | 76.80 |
| vocabulary | 397.14 | 330.91 | 66.22 |
| group | 37.73 | 0.00 | 37.73 |
| embedding open | 20.71 | 0.00 | 20.71 |
