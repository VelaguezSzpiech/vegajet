# Nano fast · jointD5 · M 8 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 14.6392 ms, submit through join 14.4395 ms.
DERIVED scaling factor 0.918526 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 2523.91 | 0.00 | 2523.91 |
| exchange mix | 1336.08 | 0.00 | 1336.08 |
| stage1 routing | 1110.49 | 0.00 | 1110.49 |
| recur lanes large | 1019.11 | 0.00 | 1019.11 |
| ffn up | 968.32 | 204.53 | 763.79 |
| combined projections | 1439.66 | 714.81 | 724.85 |
| expert down | 1487.24 | 865.23 | 622.01 |
| collapse | 448.69 | 0.00 | 448.69 |
| tile2d | 369.88 | 0.00 | 369.88 |
| full chunk | 305.12 | 0.00 | 305.12 |
| expert up | 875.54 | 619.10 | 256.44 |
| norm3072 | 224.23 | 0.00 | 224.23 |
| latent down | 374.49 | 172.67 | 201.82 |
| host | 199.74 | 0.00 | 199.74 |
| open projections | 475.25 | 279.17 | 196.07 |
| attention output | 251.46 | 108.57 | 142.89 |
| ep | 130.58 | 0.00 | 130.58 |
| stage2 expert up | 362.02 | 246.02 | 116.00 |
| vocabulary | 429.64 | 330.91 | 98.72 |
| index projection | 86.34 | 15.51 | 70.83 |
| ffn down | 128.52 | 62.04 | 66.48 |
| attention | 60.66 | 0.00 | 60.66 |
| embedding open | 32.22 | 0.00 | 32.22 |
