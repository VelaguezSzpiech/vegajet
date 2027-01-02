# Nano fast · joint2 · M 1 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 6.6452 ms, submit through join 6.4720 ms.
DERIVED scaling factor 0.868075 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 942.01 | 0.00 | 942.01 |
| exchange mix | 880.41 | 0.00 | 880.41 |
| attention | 572.58 | 52.10 | 520.48 |
| stage1 routing | 360.09 | 0.00 | 360.09 |
| tile2d | 255.79 | 0.00 | 255.79 |
| expert up | 410.28 | 181.15 | 229.13 |
| layernorm | 217.03 | 0.00 | 217.03 |
| ffn up | 383.34 | 207.08 | 176.26 |
| host | 173.19 | 0.00 | 173.19 |
| latent down | 322.77 | 172.18 | 150.59 |
| expert down | 246.34 | 129.80 | 116.53 |
| attention output | 214.15 | 105.66 | 108.49 |
| combined projections | 783.98 | 714.81 | 69.16 |
| index projection | 64.47 | 15.51 | 48.96 |
| open projections | 322.41 | 279.17 | 43.24 |
| collapse | 40.35 | 0.00 | 40.35 |
| vocabulary | 358.35 | 330.91 | 27.44 |
| ffn down | 87.72 | 62.04 | 25.68 |
| embedding open | 9.93 | 0.00 | 9.93 |
