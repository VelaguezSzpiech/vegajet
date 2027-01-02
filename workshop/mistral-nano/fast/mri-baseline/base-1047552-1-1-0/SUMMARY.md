# Nano fast · baseline · M 1 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 9.0203 ms, submit through join 8.6728 ms.
DERIVED scaling factor 0.915895 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 2904.89 | 0.00 | 2904.89 |
| exchange mix | 876.03 | 0.00 | 876.03 |
| combined projections | 1930.19 | 1310.24 | 619.95 |
| attention | 603.72 | 52.10 | 551.62 |
| stage1 routing | 375.55 | 0.00 | 375.55 |
| host | 347.53 | 0.00 | 347.53 |
| tile2d | 264.29 | 0.00 | 264.29 |
| expert up | 430.65 | 181.45 | 249.20 |
| layernorm | 227.62 | 0.00 | 227.62 |
| expert down | 265.17 | 129.95 | 135.22 |
| attention output | 138.59 | 62.04 | 76.55 |
| vocabulary | 380.94 | 330.91 | 50.03 |
| collapse | 39.79 | 0.00 | 39.79 |
| open projections | 224.91 | 186.12 | 38.79 |
| embedding open | 10.44 | 0.00 | 10.44 |
