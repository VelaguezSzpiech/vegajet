# Nano fast · baseline · M 1 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 7.0972 ms, submit through join 6.8193 ms.
DERIVED scaling factor 0.906568 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1165.52 | 0.00 | 1165.52 |
| exchange mix | 846.77 | 0.00 | 846.77 |
| combined projections | 1891.10 | 1308.79 | 582.32 |
| attention | 587.27 | 52.10 | 535.17 |
| stage1 routing | 370.57 | 0.00 | 370.57 |
| host | 277.94 | 0.00 | 277.94 |
| tile2d | 262.69 | 0.00 | 262.69 |
| expert up | 425.80 | 180.69 | 245.10 |
| layernorm | 225.74 | 0.00 | 225.74 |
| expert down | 260.04 | 129.95 | 130.09 |
| attention output | 136.13 | 62.04 | 74.09 |
| vocabulary | 377.57 | 330.91 | 46.65 |
| collapse | 39.49 | 0.00 | 39.49 |
| open projections | 220.40 | 186.12 | 34.29 |
| embedding open | 10.19 | 0.00 | 10.19 |
