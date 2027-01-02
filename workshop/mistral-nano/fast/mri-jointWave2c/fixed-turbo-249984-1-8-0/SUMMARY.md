# Nano fast · jointWave2c · M 8 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 12.4057 ms, submit through join 12.2147 ms.
DERIVED scaling factor 0.900325 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1807.62 | 0.00 | 1807.62 |
| row mix i8 | 1055.88 | 0.00 | 1055.88 |
| ffn up | 974.34 | 205.38 | 768.96 |
| combined projections | 1421.58 | 714.81 | 706.76 |
| expert down | 1463.83 | 895.71 | 568.12 |
| recur lanes large | 533.17 | 0.00 | 533.17 |
| collapse | 445.34 | 0.00 | 445.34 |
| stage1 routing | 432.32 | 0.00 | 432.32 |
| tile2d | 376.07 | 0.00 | 376.07 |
| full chunk | 295.34 | 0.00 | 295.34 |
| expert up | 879.02 | 639.83 | 239.18 |
| norm3072 | 222.93 | 0.00 | 222.93 |
| latent down | 369.19 | 172.91 | 196.28 |
| host | 191.02 | 0.00 | 191.02 |
| open projections | 467.74 | 279.17 | 188.56 |
| attention output | 250.04 | 108.57 | 141.47 |
| ep | 130.55 | 0.00 | 130.55 |
| stage2 expert up | 367.40 | 256.50 | 110.91 |
| vocabulary | 418.76 | 330.91 | 87.85 |
| index projection | 84.70 | 15.51 | 69.19 |
| ffn down | 126.55 | 62.04 | 64.51 |
| attention | 59.16 | 0.00 | 59.16 |
| embedding open | 33.18 | 0.00 | 33.18 |
