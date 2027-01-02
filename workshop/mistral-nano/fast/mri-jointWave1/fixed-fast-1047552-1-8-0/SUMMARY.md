# Nano fast · jointWave1 · M 8 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 13.3283 ms, submit through join 13.1305 ms.
DERIVED scaling factor 0.908920 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 2502.51 | 0.00 | 2502.51 |
| exchange mix | 1342.57 | 0.00 | 1342.57 |
| combined projections | 1430.62 | 714.81 | 715.80 |
| ffn up | 873.42 | 204.90 | 668.53 |
| expert down | 1483.82 | 865.78 | 618.04 |
| recur lanes large | 527.66 | 0.00 | 527.66 |
| collapse | 450.90 | 0.00 | 450.90 |
| stage1 routing | 441.90 | 0.00 | 441.90 |
| tile2d | 373.28 | 0.00 | 373.28 |
| full chunk | 301.11 | 0.00 | 301.11 |
| expert up | 866.10 | 619.75 | 246.35 |
| norm3072 | 225.34 | 0.00 | 225.34 |
| latent down | 376.00 | 172.91 | 203.09 |
| host | 197.77 | 0.00 | 197.77 |
| open projections | 465.21 | 279.17 | 186.04 |
| attention output | 253.01 | 108.57 | 144.44 |
| ep | 130.68 | 0.00 | 130.68 |
| stage2 expert up | 358.30 | 245.12 | 113.18 |
| vocabulary | 420.84 | 330.91 | 89.93 |
| index projection | 85.09 | 15.51 | 69.58 |
| ffn down | 129.14 | 62.04 | 67.10 |
| attention | 60.16 | 0.00 | 60.16 |
| embedding open | 32.85 | 0.00 | 32.85 |
