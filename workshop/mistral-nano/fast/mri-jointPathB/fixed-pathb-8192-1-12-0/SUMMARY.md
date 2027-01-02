# Nano fast · jointPathB · M 12 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 13.1448 ms, submit through join 12.9830 ms.
DERIVED scaling factor 0.931421 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| row mix | 1587.79 | 0.00 | 1587.79 |
| combined projections | 1671.76 | 714.81 | 956.95 |
| expert down | 1997.12 | 1133.83 | 863.28 |
| ffn up | 1047.29 | 204.66 | 842.64 |
| recur lanes large | 776.66 | 0.00 | 776.66 |
| stage1 routing | 418.74 | 0.00 | 418.74 |
| collapse | 400.11 | 0.00 | 400.11 |
| tile2d | 395.88 | 0.00 | 395.88 |
| full chunk | 370.10 | 0.00 | 370.10 |
| expert up | 1114.07 | 807.54 | 306.53 |
| latent down | 451.64 | 171.70 | 279.94 |
| index | 277.64 | 0.00 | 277.64 |
| open projections | 532.69 | 279.17 | 253.51 |
| norm3072 | 212.97 | 0.00 | 212.97 |
| attention output | 271.42 | 108.57 | 162.85 |
| host | 161.78 | 0.00 | 161.78 |
| collapse ep | 146.08 | 0.00 | 146.08 |
| vocabulary | 475.57 | 330.91 | 144.66 |
| stage2 expert up | 460.79 | 326.29 | 134.50 |
| ffn down | 139.64 | 62.04 | 77.60 |
| index projection | 91.12 | 15.51 | 75.61 |
| attention | 62.32 | 0.00 | 62.32 |
| embedding open | 44.03 | 0.00 | 44.03 |
| group | 37.63 | 0.00 | 37.63 |
