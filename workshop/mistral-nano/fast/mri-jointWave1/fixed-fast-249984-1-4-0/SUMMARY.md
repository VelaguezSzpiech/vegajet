# Nano fast · jointWave1 · M 4 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 10.1788 ms, submit through join 9.9107 ms.
DERIVED scaling factor 0.894478 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1229.88 | 0.00 | 1229.88 |
| exchange mix | 897.01 | 0.00 | 897.01 |
| ffn up | 818.08 | 205.87 | 612.21 |
| combined projections | 1226.47 | 714.81 | 511.66 |
| attention | 469.40 | 0.00 | 469.40 |
| collapse | 440.13 | 0.00 | 440.13 |
| stage1 routing | 397.34 | 0.00 | 397.34 |
| expert down | 940.62 | 543.86 | 396.76 |
| recur lanes large | 346.99 | 0.00 | 346.99 |
| tile2d | 310.55 | 0.00 | 310.55 |
| host | 268.08 | 0.00 | 268.08 |
| norm3072 | 216.34 | 0.00 | 216.34 |
| expert up | 591.89 | 389.52 | 202.37 |
| open projections | 452.20 | 279.17 | 173.03 |
| latent down | 334.64 | 172.06 | 162.58 |
| attention output | 246.22 | 108.57 | 137.65 |
| ep | 127.23 | 0.00 | 127.23 |
| stage2 expert up | 251.26 | 154.17 | 97.10 |
| index projection | 87.63 | 15.51 | 72.13 |
| ffn down | 123.08 | 62.04 | 61.04 |
| vocabulary | 383.46 | 330.91 | 52.54 |
| embedding open | 20.29 | 0.00 | 20.29 |
