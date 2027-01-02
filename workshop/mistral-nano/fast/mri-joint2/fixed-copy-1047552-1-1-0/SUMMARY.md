# Nano fast · joint2 · M 1 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 6.6478 ms, submit through join 6.4880 ms.
DERIVED scaling factor 0.882075 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 945.40 | 0.00 | 945.40 |
| exchange mix | 836.61 | 0.00 | 836.61 |
| attention | 579.81 | 52.10 | 527.70 |
| stage1 routing | 364.93 | 0.00 | 364.93 |
| tile2d | 258.67 | 0.00 | 258.67 |
| expert up | 413.88 | 181.00 | 232.88 |
| layernorm | 219.61 | 0.00 | 219.61 |
| ffn up | 386.84 | 207.20 | 179.64 |
| host | 159.82 | 0.00 | 159.82 |
| latent down | 325.37 | 172.06 | 153.31 |
| expert down | 250.05 | 129.65 | 120.40 |
| attention output | 215.72 | 106.63 | 109.09 |
| combined projections | 795.14 | 714.81 | 80.32 |
| index projection | 65.32 | 15.51 | 49.81 |
| open projections | 326.81 | 279.17 | 47.64 |
| collapse | 39.58 | 0.00 | 39.58 |
| vocabulary | 365.19 | 330.91 | 34.28 |
| ffn down | 89.02 | 62.04 | 26.98 |
| embedding open | 10.02 | 0.00 | 10.02 |
