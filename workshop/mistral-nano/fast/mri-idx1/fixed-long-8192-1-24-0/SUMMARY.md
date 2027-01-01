# Nano fast · idx1 · M 24 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 24.1919 ms, submit through join 23.8259 ms.
DERIVED scaling factor 0.946110 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| recur lanes large | 2996.86 | 0.00 | 2996.86 |
| stage1 routing | 2600.67 | 0.00 | 2600.67 |
| row mix | 2550.86 | 0.00 | 2550.86 |
| expert down | 3767.07 | 1790.87 | 1976.20 |
| combined projections | 2620.19 | 714.81 | 1905.38 |
| ffn up | 1557.07 | 204.78 | 1352.29 |
| collapse | 783.11 | 0.00 | 783.11 |
| expert up | 1913.26 | 1272.12 | 641.14 |
| full chunk | 597.11 | 0.00 | 597.11 |
| index | 419.85 | 0.00 | 419.85 |
| tile2d | 383.74 | 0.00 | 383.74 |
| host | 365.99 | 0.00 | 365.99 |
| latent down | 508.36 | 172.67 | 335.70 |
| open projections | 610.01 | 279.17 | 330.84 |
| vocabulary | 596.84 | 330.91 | 265.93 |
| stage2 expert up | 779.97 | 518.75 | 261.22 |
| norm3072 | 219.99 | 0.00 | 219.99 |
| attention output | 294.01 | 108.57 | 185.45 |
| ep | 136.66 | 0.00 | 136.66 |
| ffn down | 181.39 | 62.04 | 119.35 |
| attention | 89.99 | 0.00 | 89.99 |
| embedding open | 86.36 | 0.00 | 86.36 |
| index projection | 96.16 | 15.51 | 80.65 |
| group | 36.37 | 0.00 | 36.37 |
