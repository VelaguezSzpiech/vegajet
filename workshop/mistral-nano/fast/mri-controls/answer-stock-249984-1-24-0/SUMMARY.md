# Nano fast · controls · M 24 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 25.2001 ms, submit through join 24.9196 ms.
DERIVED scaling factor 0.945212 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| recur lanes large | 2982.75 | 0.00 | 2982.75 |
| stage1 routing | 2595.59 | 0.00 | 2595.59 |
| row mix | 2583.11 | 0.00 | 2583.11 |
| expert down | 3782.25 | 1802.60 | 1979.65 |
| combined projections | 2614.72 | 714.81 | 1899.91 |
| index | 1473.09 | 0.00 | 1473.09 |
| ffn up | 1583.95 | 204.53 | 1379.42 |
| collapse | 795.49 | 0.00 | 795.49 |
| expert up | 1905.40 | 1280.10 | 625.30 |
| full chunk | 609.06 | 0.00 | 609.06 |
| tile2d | 377.14 | 0.00 | 377.14 |
| open projections | 610.76 | 279.17 | 331.58 |
| latent down | 498.43 | 172.67 | 325.76 |
| host | 280.48 | 0.00 | 280.48 |
| stage2 expert up | 786.11 | 522.49 | 263.62 |
| vocabulary | 593.71 | 330.91 | 262.79 |
| norm3072 | 214.94 | 0.00 | 214.94 |
| attention output | 291.47 | 108.57 | 182.90 |
| ep | 140.72 | 0.00 | 140.72 |
| ffn down | 179.29 | 62.04 | 117.25 |
| attention | 94.14 | 0.00 | 94.14 |
| index projection | 94.75 | 15.51 | 79.24 |
| embedding open | 77.02 | 0.00 | 77.02 |
| group | 35.73 | 0.00 | 35.73 |
