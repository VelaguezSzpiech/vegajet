# Nano fast · joint2 · M 12 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 18.5956 ms, submit through join 18.3743 ms.
DERIVED scaling factor 0.931576 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 3597.97 | 0.00 | 3597.97 |
| recur lanes large | 1574.72 | 0.00 | 1574.72 |
| row mix | 1554.55 | 0.00 | 1554.55 |
| stage1 routing | 1424.73 | 0.00 | 1424.73 |
| ffn up | 1201.08 | 204.66 | 996.42 |
| combined projections | 1665.25 | 714.81 | 950.43 |
| expert down | 1989.46 | 1096.00 | 893.46 |
| collapse | 590.92 | 0.00 | 590.92 |
| full chunk | 392.76 | 0.00 | 392.76 |
| tile2d | 390.91 | 0.00 | 390.91 |
| expert up | 1104.96 | 787.62 | 317.34 |
| latent down | 441.70 | 172.79 | 268.92 |
| open projections | 523.79 | 279.17 | 244.62 |
| host | 221.34 | 0.00 | 221.34 |
| norm3072 | 213.03 | 0.00 | 213.03 |
| attention output | 268.96 | 108.57 | 160.40 |
| vocabulary | 473.97 | 330.91 | 143.06 |
| stage2 expert up | 450.24 | 308.38 | 141.85 |
| ep | 135.86 | 0.00 | 135.86 |
| ffn down | 138.03 | 62.04 | 76.00 |
| index projection | 89.97 | 15.51 | 74.46 |
| attention | 69.15 | 0.00 | 69.15 |
| embedding open | 43.95 | 0.00 | 43.95 |
| group | 38.32 | 0.00 | 38.32 |
