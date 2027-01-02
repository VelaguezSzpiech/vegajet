# Nano fast · jointPathB · M 8 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 11.6047 ms, submit through join 11.4241 ms.
DERIVED scaling factor 0.908018 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 1341.02 | 0.00 | 1341.02 |
| index | 1111.52 | 0.00 | 1111.52 |
| combined projections | 1436.19 | 712.88 | 723.32 |
| ffn up | 827.94 | 206.11 | 621.83 |
| expert down | 1490.43 | 896.98 | 593.45 |
| recur lanes large | 531.42 | 0.00 | 531.42 |
| stage1 routing | 442.40 | 0.00 | 442.40 |
| tile2d | 370.65 | 0.00 | 370.65 |
| full chunk | 298.25 | 0.00 | 298.25 |
| expert up | 878.37 | 636.40 | 241.97 |
| norm3072 | 228.48 | 0.00 | 228.48 |
| collapse | 204.36 | 0.00 | 204.36 |
| latent down | 364.81 | 170.97 | 193.84 |
| host | 180.61 | 0.00 | 180.61 |
| attention output | 252.04 | 108.57 | 143.47 |
| collapse ep | 138.99 | 0.00 | 138.99 |
| open projections | 412.91 | 279.17 | 133.73 |
| stage2 expert up | 366.46 | 255.47 | 110.99 |
| vocabulary | 423.04 | 330.91 | 92.13 |
| index projection | 83.66 | 15.51 | 68.15 |
| ffn down | 129.36 | 62.04 | 67.32 |
| attention | 59.20 | 0.00 | 59.20 |
| embedding open | 32.60 | 0.00 | 32.60 |
