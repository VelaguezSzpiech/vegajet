# Nano fast · idx1 · M 1 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 7.0852 ms, submit through join 6.7841 ms.
DERIVED scaling factor 0.899647 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1155.76 | 0.00 | 1155.76 |
| exchange mix | 838.36 | 0.00 | 838.36 |
| attention | 582.47 | 52.10 | 530.36 |
| stage1 routing | 368.89 | 0.00 | 368.89 |
| host | 301.09 | 0.00 | 301.09 |
| tile2d | 261.08 | 0.00 | 261.08 |
| expert up | 421.90 | 181.91 | 239.99 |
| layernorm | 223.94 | 0.00 | 223.94 |
| ffn up | 393.33 | 205.26 | 188.06 |
| latent down | 334.27 | 172.55 | 161.73 |
| expert down | 257.98 | 129.80 | 128.18 |
| attention output | 222.75 | 107.60 | 115.15 |
| combined projections | 813.21 | 714.81 | 98.40 |
| index projection | 66.47 | 15.51 | 50.96 |
| open projections | 329.23 | 279.17 | 50.06 |
| vocabulary | 372.78 | 330.91 | 41.86 |
| collapse | 39.26 | 0.00 | 39.26 |
| ffn down | 92.16 | 62.04 | 30.12 |
| embedding open | 10.26 | 0.00 | 10.26 |
