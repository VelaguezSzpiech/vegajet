# Nano fast · joint2 · M 1 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 6.4341 ms, submit through join 6.2778 ms.
DERIVED scaling factor 0.868738 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 853.90 | 0.00 | 853.90 |
| index | 801.01 | 0.00 | 801.01 |
| attention | 563.57 | 52.10 | 511.46 |
| stage1 routing | 359.68 | 0.00 | 359.68 |
| tile2d | 255.22 | 0.00 | 255.22 |
| expert up | 409.58 | 181.45 | 228.13 |
| layernorm | 215.32 | 0.00 | 215.32 |
| ffn up | 381.02 | 207.20 | 173.82 |
| host | 156.28 | 0.00 | 156.28 |
| latent down | 317.41 | 172.06 | 145.35 |
| expert down | 245.16 | 129.80 | 115.35 |
| attention output | 212.63 | 106.63 | 106.00 |
| combined projections | 781.75 | 714.81 | 66.93 |
| index projection | 64.23 | 15.51 | 48.72 |
| open projections | 321.61 | 279.17 | 42.43 |
| collapse | 39.19 | 0.00 | 39.19 |
| vocabulary | 359.34 | 330.91 | 28.43 |
| ffn down | 87.43 | 62.04 | 25.39 |
| embedding open | 9.80 | 0.00 | 9.80 |
