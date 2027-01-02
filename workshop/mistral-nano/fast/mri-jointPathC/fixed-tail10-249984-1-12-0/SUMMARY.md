# Nano fast · jointPathC · M 12 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 13.5695 ms, submit through join 13.3774 ms.
DERIVED scaling factor 0.926940 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1460.45 | 0.00 | 1460.45 |
| row mix i8 | 1206.88 | 0.00 | 1206.88 |
| combined projections | 1662.39 | 713.84 | 948.54 |
| ffn up | 1067.75 | 204.66 | 863.09 |
| recur lanes large | 717.12 | 0.00 | 717.12 |
| expert down | 1687.57 | 1138.34 | 549.24 |
| stage1 routing | 534.67 | 0.00 | 534.67 |
| collapse | 397.39 | 0.00 | 397.39 |
| tile2d | 394.25 | 0.00 | 394.25 |
| full chunk | 383.36 | 0.00 | 383.36 |
| latent down | 445.35 | 172.42 | 272.93 |
| norm3072 | 260.49 | 0.00 | 260.49 |
| open projections | 531.51 | 279.17 | 252.33 |
| host | 192.08 | 0.00 | 192.08 |
| expert up | 984.71 | 813.62 | 171.09 |
| attention output | 267.56 | 108.57 | 159.00 |
| collapse ep | 149.39 | 0.00 | 149.39 |
| vocabulary | 477.62 | 330.91 | 146.71 |
| stage2 expert up | 408.50 | 324.72 | 83.78 |
| ffn down | 140.78 | 62.04 | 78.74 |
| index projection | 89.36 | 15.51 | 73.85 |
| attention | 65.91 | 0.00 | 65.91 |
| embedding open | 44.38 | 0.00 | 44.38 |
