# Nano fast · idx1 · M 1 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 6.1637 ms, submit through join 5.7591 ms.
DERIVED scaling factor 0.892003 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 796.70 | 0.00 | 796.70 |
| attention | 568.31 | 52.10 | 516.21 |
| host | 404.59 | 0.00 | 404.59 |
| stage1 routing | 365.72 | 0.00 | 365.72 |
| tile2d | 258.50 | 0.00 | 258.50 |
| expert up | 421.42 | 182.36 | 239.06 |
| index | 237.34 | 0.00 | 237.34 |
| layernorm | 221.11 | 0.00 | 221.11 |
| ffn up | 389.31 | 205.26 | 184.04 |
| latent down | 319.02 | 172.06 | 146.96 |
| expert down | 253.72 | 129.50 | 124.22 |
| attention output | 219.40 | 108.57 | 110.83 |
| combined projections | 804.12 | 714.81 | 89.31 |
| index projection | 65.08 | 15.51 | 49.57 |
| open projections | 327.90 | 279.17 | 48.73 |
| vocabulary | 371.22 | 330.91 | 40.30 |
| collapse | 39.25 | 0.00 | 39.25 |
| ffn down | 90.84 | 62.04 | 28.80 |
| embedding open | 10.13 | 0.00 | 10.13 |
