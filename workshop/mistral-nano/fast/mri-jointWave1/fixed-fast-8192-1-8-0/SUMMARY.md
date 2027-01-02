# Nano fast · jointWave1 · M 8 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 10.9745 ms, submit through join 10.8116 ms.
DERIVED scaling factor 0.907450 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 1331.92 | 0.00 | 1331.92 |
| combined projections | 1433.61 | 714.81 | 718.80 |
| ffn up | 851.22 | 204.66 | 646.57 |
| expert down | 1482.05 | 895.73 | 586.31 |
| recur lanes large | 525.64 | 0.00 | 525.64 |
| collapse | 440.57 | 0.00 | 440.57 |
| stage1 routing | 436.85 | 0.00 | 436.85 |
| tile2d | 371.30 | 0.00 | 371.30 |
| full chunk | 289.65 | 0.00 | 289.65 |
| index | 244.41 | 0.00 | 244.41 |
| expert up | 874.58 | 637.23 | 237.35 |
| norm3072 | 224.81 | 0.00 | 224.81 |
| latent down | 368.96 | 172.91 | 196.05 |
| open projections | 465.36 | 279.17 | 186.19 |
| host | 162.89 | 0.00 | 162.89 |
| attention output | 252.08 | 108.57 | 143.51 |
| ep | 127.38 | 0.00 | 127.38 |
| stage2 expert up | 366.21 | 258.51 | 107.70 |
| vocabulary | 421.12 | 330.91 | 90.20 |
| index projection | 84.74 | 15.51 | 69.23 |
| ffn down | 128.05 | 62.04 | 66.01 |
| attention | 59.15 | 0.00 | 59.15 |
| embedding open | 31.91 | 0.00 | 31.91 |
