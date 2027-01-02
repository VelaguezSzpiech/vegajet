# Nano fast · joint2 · M 1 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 5.8877 ms, submit through join 5.7300 ms.
DERIVED scaling factor 0.883288 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 840.88 | 0.00 | 840.88 |
| attention | 566.85 | 52.10 | 514.74 |
| stage1 routing | 361.38 | 0.00 | 361.38 |
| tile2d | 254.49 | 0.00 | 254.49 |
| index | 232.26 | 0.00 | 232.26 |
| expert up | 413.10 | 181.60 | 231.49 |
| layernorm | 217.34 | 0.00 | 217.34 |
| ffn up | 383.45 | 207.08 | 176.37 |
| host | 157.75 | 0.00 | 157.75 |
| latent down | 312.47 | 172.30 | 140.17 |
| expert down | 249.90 | 130.26 | 119.64 |
| attention output | 211.34 | 108.57 | 102.77 |
| combined projections | 793.85 | 714.81 | 79.04 |
| index projection | 64.96 | 15.51 | 49.45 |
| open projections | 324.21 | 279.17 | 45.04 |
| collapse | 39.80 | 0.00 | 39.80 |
| vocabulary | 364.90 | 330.91 | 33.99 |
| ffn down | 88.66 | 62.04 | 26.62 |
| embedding open | 10.12 | 0.00 | 10.12 |
