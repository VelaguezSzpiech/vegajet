# Nano fast · idx1 · M 1 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 7.3016 ms, submit through join 7.1399 ms.
DERIVED scaling factor 0.897981 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1466.37 | 0.00 | 1466.37 |
| exchange mix | 860.34 | 0.00 | 860.34 |
| attention | 591.12 | 52.10 | 539.02 |
| stage1 routing | 369.75 | 0.00 | 369.75 |
| tile2d | 261.92 | 0.00 | 261.92 |
| expert up | 421.58 | 181.60 | 239.98 |
| layernorm | 222.05 | 0.00 | 222.05 |
| ffn up | 395.90 | 205.50 | 190.40 |
| latent down | 345.00 | 172.30 | 172.70 |
| host | 161.75 | 0.00 | 161.75 |
| expert down | 259.73 | 129.95 | 129.78 |
| attention output | 221.73 | 108.57 | 113.16 |
| combined projections | 812.74 | 714.81 | 97.93 |
| open projections | 331.71 | 279.17 | 52.54 |
| index projection | 66.34 | 15.51 | 50.83 |
| vocabulary | 372.23 | 330.91 | 41.32 |
| collapse | 39.22 | 0.00 | 39.22 |
| ffn down | 92.13 | 62.04 | 30.09 |
| embedding open | 9.99 | 0.00 | 9.99 |
