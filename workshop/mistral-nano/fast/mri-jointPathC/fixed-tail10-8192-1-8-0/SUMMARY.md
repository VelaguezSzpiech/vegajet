# Nano fast · jointPathC · M 8 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 10.2061 ms, submit through join 10.0405 ms.
DERIVED scaling factor 0.905090 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| row mix i8 | 1032.41 | 0.00 | 1032.41 |
| ffn up | 936.64 | 204.78 | 731.86 |
| combined projections | 1426.49 | 714.81 | 711.68 |
| recur lanes large | 529.63 | 0.00 | 529.63 |
| stage1 routing | 477.51 | 0.00 | 477.51 |
| expert down | 1285.25 | 891.28 | 393.97 |
| tile2d | 378.13 | 0.00 | 378.13 |
| full chunk | 288.33 | 0.00 | 288.33 |
| index | 243.95 | 0.00 | 243.95 |
| norm3072 | 241.80 | 0.00 | 241.80 |
| collapse | 202.81 | 0.00 | 202.81 |
| latent down | 367.97 | 172.67 | 195.31 |
| host | 165.58 | 0.00 | 165.58 |
| attention output | 253.91 | 108.57 | 145.34 |
| expert up | 777.01 | 635.98 | 141.03 |
| collapse ep | 138.67 | 0.00 | 138.67 |
| open projections | 411.62 | 279.17 | 132.45 |
| vocabulary | 424.26 | 330.91 | 93.34 |
| index projection | 82.70 | 15.51 | 67.19 |
| ffn down | 128.34 | 62.04 | 66.30 |
| stage2 expert up | 321.51 | 255.30 | 66.21 |
| attention | 58.96 | 0.00 | 58.96 |
| embedding open | 32.57 | 0.00 | 32.57 |
