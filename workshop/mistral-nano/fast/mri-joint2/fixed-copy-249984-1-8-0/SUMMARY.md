# Nano fast · joint2 · M 8 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 14.5088 ms, submit through join 14.3205 ms.
DERIVED scaling factor 0.914683 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1817.82 | 0.00 | 1817.82 |
| exchange mix | 1305.52 | 0.00 | 1305.52 |
| recur lanes large | 1109.24 | 0.00 | 1109.24 |
| stage1 routing | 1049.32 | 0.00 | 1049.32 |
| attention | 822.76 | 0.00 | 822.76 |
| ffn up | 984.22 | 204.78 | 779.45 |
| combined projections | 1448.98 | 713.84 | 735.13 |
| expert down | 1494.21 | 896.98 | 597.23 |
| collapse | 542.35 | 0.00 | 542.35 |
| tile2d | 370.00 | 0.00 | 370.00 |
| expert up | 881.34 | 639.94 | 241.40 |
| norm3072 | 210.44 | 0.00 | 210.44 |
| host | 188.33 | 0.00 | 188.33 |
| latent down | 359.95 | 172.67 | 187.28 |
| open projections | 464.00 | 279.17 | 184.83 |
| attention output | 253.50 | 108.57 | 144.93 |
| ep | 128.99 | 0.00 | 128.99 |
| stage2 expert up | 368.57 | 257.04 | 111.53 |
| vocabulary | 426.46 | 330.91 | 95.55 |
| index projection | 86.47 | 15.51 | 70.96 |
| ffn down | 128.79 | 62.04 | 66.75 |
| group | 36.00 | 0.00 | 36.00 |
| embedding open | 31.56 | 0.00 | 31.56 |
