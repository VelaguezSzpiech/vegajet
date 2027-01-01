# Nano fast · joint2 · M 1 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 6.4416 ms, submit through join 6.2998 ms.
DERIVED scaling factor 0.880694 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 826.29 | 0.00 | 826.29 |
| index | 801.34 | 0.00 | 801.34 |
| attention | 569.76 | 52.10 | 517.66 |
| stage1 routing | 363.77 | 0.00 | 363.77 |
| tile2d | 257.75 | 0.00 | 257.75 |
| expert up | 412.59 | 181.45 | 231.14 |
| layernorm | 217.74 | 0.00 | 217.74 |
| ffn up | 384.92 | 207.32 | 177.60 |
| latent down | 320.42 | 172.30 | 148.12 |
| host | 141.78 | 0.00 | 141.78 |
| expert down | 248.50 | 130.26 | 118.24 |
| attention output | 213.14 | 107.60 | 105.54 |
| combined projections | 791.31 | 714.81 | 76.50 |
| index projection | 65.07 | 15.51 | 49.56 |
| open projections | 325.54 | 279.17 | 46.37 |
| collapse | 39.38 | 0.00 | 39.38 |
| vocabulary | 363.83 | 330.91 | 32.92 |
| ffn down | 88.47 | 62.04 | 26.43 |
| embedding open | 9.95 | 0.00 | 9.95 |
