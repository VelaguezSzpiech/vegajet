# Nano fast · controls · M 1 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 7.0567 ms, submit through join 6.8126 ms.
DERIVED scaling factor 0.884268 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1145.52 | 0.00 | 1145.52 |
| exchange mix | 894.07 | 0.00 | 894.07 |
| attention | 573.22 | 52.10 | 521.11 |
| stage1 routing | 363.29 | 0.00 | 363.29 |
| tile2d | 285.37 | 0.00 | 285.37 |
| host | 244.11 | 0.00 | 244.11 |
| expert up | 416.42 | 181.30 | 235.12 |
| layernorm | 224.25 | 0.00 | 224.25 |
| ffn up | 394.81 | 206.96 | 187.85 |
| latent down | 335.28 | 172.06 | 163.22 |
| expert down | 251.31 | 129.95 | 121.35 |
| attention output | 223.47 | 105.66 | 117.81 |
| combined projections | 800.37 | 714.81 | 85.55 |
| index projection | 67.20 | 15.51 | 51.69 |
| open projections | 325.48 | 279.17 | 46.31 |
| collapse | 42.13 | 0.00 | 42.13 |
| vocabulary | 370.58 | 330.91 | 39.67 |
| ffn down | 89.81 | 62.04 | 27.77 |
| embedding open | 10.05 | 0.00 | 10.05 |
