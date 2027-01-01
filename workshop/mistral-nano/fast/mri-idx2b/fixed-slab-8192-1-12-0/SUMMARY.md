# Nano fast · idx2b · M 12 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 15.3136 ms, submit through join 14.9847 ms.
DERIVED scaling factor 0.912448 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| row mix | 1548.94 | 0.00 | 1548.94 |
| recur lanes large | 1529.99 | 0.00 | 1529.99 |
| stage1 routing | 1410.64 | 0.00 | 1410.64 |
| ffn up | 1155.78 | 204.78 | 951.00 |
| combined projections | 1650.47 | 713.84 | 936.63 |
| expert down | 2056.00 | 1222.30 | 833.70 |
| collapse | 577.32 | 0.00 | 577.32 |
| tile2d | 385.02 | 0.00 | 385.02 |
| full chunk | 367.61 | 0.00 | 367.61 |
| host | 328.83 | 0.00 | 328.83 |
| expert up | 1146.95 | 867.19 | 279.76 |
| index | 268.66 | 0.00 | 268.66 |
| latent down | 439.80 | 172.55 | 267.25 |
| open projections | 524.26 | 279.17 | 245.08 |
| norm3072 | 204.83 | 0.00 | 204.83 |
| attention output | 266.36 | 108.57 | 157.79 |
| vocabulary | 470.53 | 330.91 | 139.62 |
| ep | 135.41 | 0.00 | 135.41 |
| stage2 expert up | 478.49 | 355.11 | 123.37 |
| ffn down | 138.62 | 62.04 | 76.58 |
| index projection | 86.79 | 15.51 | 71.28 |
| attention | 61.50 | 0.00 | 61.50 |
| embedding open | 43.69 | 0.00 | 43.69 |
| group | 37.08 | 0.00 | 37.08 |
