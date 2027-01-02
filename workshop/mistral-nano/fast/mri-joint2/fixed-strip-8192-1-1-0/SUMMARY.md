# Nano fast · joint2 · M 1 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 5.8796 ms, submit through join 5.7222 ms.
DERIVED scaling factor 0.879731 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 844.59 | 0.00 | 844.59 |
| attention | 563.92 | 52.10 | 511.82 |
| stage1 routing | 360.06 | 0.00 | 360.06 |
| tile2d | 254.11 | 0.00 | 254.11 |
| expert up | 412.57 | 180.85 | 231.72 |
| index | 231.10 | 0.00 | 231.10 |
| layernorm | 217.80 | 0.00 | 217.80 |
| ffn up | 382.73 | 206.96 | 175.77 |
| host | 157.40 | 0.00 | 157.40 |
| latent down | 312.00 | 172.42 | 139.58 |
| expert down | 249.08 | 129.80 | 119.28 |
| attention output | 211.25 | 107.60 | 103.65 |
| combined projections | 791.44 | 714.81 | 76.63 |
| index projection | 64.62 | 15.51 | 49.11 |
| open projections | 323.12 | 279.17 | 43.94 |
| collapse | 40.47 | 0.00 | 40.47 |
| vocabulary | 364.11 | 330.91 | 33.20 |
| ffn down | 88.77 | 62.04 | 26.73 |
| embedding open | 10.43 | 0.00 | 10.43 |
