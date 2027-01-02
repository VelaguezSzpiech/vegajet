# Nano fast · idx2b · M 1 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 5.9338 ms, submit through join 5.7179 ms.
DERIVED scaling factor 0.882368 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 803.31 | 0.00 | 803.31 |
| attention | 566.23 | 52.10 | 514.13 |
| stage1 routing | 349.24 | 0.00 | 349.24 |
| tile2d | 277.77 | 0.00 | 277.77 |
| index | 235.27 | 0.00 | 235.27 |
| expert up | 411.43 | 182.06 | 229.37 |
| layernorm | 220.13 | 0.00 | 220.13 |
| host | 215.93 | 0.00 | 215.93 |
| ffn up | 389.34 | 206.23 | 183.11 |
| latent down | 314.44 | 172.42 | 142.02 |
| expert down | 252.15 | 128.89 | 123.25 |
| attention output | 209.72 | 104.69 | 105.03 |
| combined projections | 795.01 | 714.81 | 80.20 |
| index projection | 65.05 | 15.51 | 49.54 |
| open projections | 322.52 | 279.17 | 43.35 |
| collapse | 38.65 | 0.00 | 38.65 |
| vocabulary | 366.96 | 330.79 | 36.17 |
| ffn down | 90.74 | 62.04 | 28.70 |
| embedding open | 9.95 | 0.00 | 9.95 |
