# Nano fast · jointPathC · M 12 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 12.3554 ms, submit through join 12.1718 ms.
DERIVED scaling factor 0.930769 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| row mix i8 | 1220.93 | 0.00 | 1220.93 |
| combined projections | 1666.57 | 712.88 | 953.70 |
| ffn up | 1055.03 | 204.53 | 850.50 |
| recur lanes large | 718.63 | 0.00 | 718.63 |
| expert down | 1680.81 | 1126.24 | 554.57 |
| stage1 routing | 535.42 | 0.00 | 535.42 |
| collapse | 396.88 | 0.00 | 396.88 |
| tile2d | 395.66 | 0.00 | 395.66 |
| full chunk | 368.67 | 0.00 | 368.67 |
| index | 277.12 | 0.00 | 277.12 |
| latent down | 440.28 | 172.55 | 267.73 |
| norm3072 | 260.80 | 0.00 | 260.80 |
| open projections | 532.34 | 279.17 | 253.16 |
| host | 183.59 | 0.00 | 183.59 |
| expert up | 984.02 | 803.63 | 180.39 |
| attention output | 269.31 | 108.57 | 160.75 |
| collapse ep | 148.55 | 0.00 | 148.55 |
| vocabulary | 475.65 | 330.91 | 144.73 |
| stage2 expert up | 407.33 | 322.60 | 84.73 |
| ffn down | 141.34 | 62.04 | 79.30 |
| index projection | 89.50 | 15.51 | 73.99 |
| attention | 62.86 | 0.00 | 62.86 |
| embedding open | 44.09 | 0.00 | 44.09 |
