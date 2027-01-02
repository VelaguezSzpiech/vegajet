# Nano fast · jointWave1 · M 8 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 12.6640 ms, submit through join 12.4276 ms.
DERIVED scaling factor 0.908318 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1811.19 | 0.00 | 1811.19 |
| exchange mix | 1310.73 | 0.00 | 1310.73 |
| combined projections | 1434.29 | 714.81 | 719.48 |
| ffn up | 879.12 | 204.90 | 674.22 |
| expert down | 1496.12 | 896.98 | 599.14 |
| recur lanes large | 526.50 | 0.00 | 526.50 |
| collapse | 445.49 | 0.00 | 445.49 |
| stage1 routing | 439.42 | 0.00 | 439.42 |
| tile2d | 373.04 | 0.00 | 373.04 |
| full chunk | 297.66 | 0.00 | 297.66 |
| expert up | 877.63 | 639.94 | 237.69 |
| host | 236.35 | 0.00 | 236.35 |
| norm3072 | 224.75 | 0.00 | 224.75 |
| latent down | 373.92 | 172.79 | 201.14 |
| open projections | 464.99 | 279.17 | 185.81 |
| attention output | 252.84 | 108.57 | 144.27 |
| ep | 129.38 | 0.00 | 129.38 |
| stage2 expert up | 366.51 | 257.04 | 109.47 |
| vocabulary | 419.32 | 330.91 | 88.40 |
| index projection | 85.13 | 15.51 | 69.62 |
| ffn down | 128.02 | 62.04 | 65.99 |
| attention | 59.48 | 0.00 | 59.48 |
| embedding open | 32.12 | 0.00 | 32.12 |
