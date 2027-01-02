# Nano fast · baseline · M 1 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 5.9177 ms, submit through join 5.7196 ms.
DERIVED scaling factor 0.884011 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 819.27 | 0.00 | 819.27 |
| combined projections | 1827.53 | 1311.94 | 515.60 |
| attention | 566.72 | 52.10 | 514.62 |
| stage1 routing | 361.10 | 0.00 | 361.10 |
| tile2d | 253.61 | 0.00 | 253.61 |
| expert up | 416.40 | 180.09 | 236.32 |
| index | 234.26 | 0.00 | 234.26 |
| layernorm | 220.19 | 0.00 | 220.19 |
| host | 198.11 | 0.00 | 198.11 |
| expert down | 255.23 | 130.11 | 125.13 |
| attention output | 132.46 | 62.04 | 70.42 |
| collapse | 38.65 | 0.00 | 38.65 |
| vocabulary | 369.52 | 330.91 | 38.60 |
| open projections | 214.67 | 186.12 | 28.56 |
| embedding open | 9.97 | 0.00 | 9.97 |
