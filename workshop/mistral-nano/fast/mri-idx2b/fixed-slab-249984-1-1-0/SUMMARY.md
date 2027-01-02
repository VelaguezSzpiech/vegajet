# Nano fast · idx2b · M 1 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 6.1018 ms, submit through join 5.9077 ms.
DERIVED scaling factor 0.883494 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 797.30 | 0.00 | 797.30 |
| attention | 571.66 | 52.10 | 519.55 |
| index | 400.40 | 0.00 | 400.40 |
| stage1 routing | 352.94 | 0.00 | 352.94 |
| tile2d | 278.05 | 0.00 | 278.05 |
| expert up | 412.03 | 182.06 | 229.97 |
| layernorm | 220.45 | 0.00 | 220.45 |
| host | 194.09 | 0.00 | 194.09 |
| ffn up | 390.43 | 206.47 | 183.96 |
| latent down | 328.70 | 172.55 | 156.15 |
| expert down | 253.53 | 128.74 | 124.79 |
| attention output | 208.47 | 105.66 | 102.81 |
| combined projections | 798.64 | 714.81 | 83.83 |
| index projection | 65.73 | 15.51 | 50.22 |
| open projections | 323.01 | 279.17 | 43.83 |
| collapse | 38.59 | 0.00 | 38.59 |
| vocabulary | 367.25 | 330.79 | 36.46 |
| ffn down | 90.51 | 62.04 | 28.47 |
| embedding open | 10.07 | 0.00 | 10.07 |
