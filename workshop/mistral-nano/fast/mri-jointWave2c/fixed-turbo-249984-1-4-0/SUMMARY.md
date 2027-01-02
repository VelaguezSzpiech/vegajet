# Nano fast · jointWave2c · M 4 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 10.1709 ms, submit through join 9.9896 ms.
DERIVED scaling factor 0.888951 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1219.47 | 0.00 | 1219.47 |
| row mix i8 | 856.19 | 0.00 | 856.19 |
| ffn up | 948.99 | 205.62 | 743.36 |
| combined projections | 1205.83 | 714.81 | 491.02 |
| attention | 464.58 | 0.00 | 464.58 |
| collapse | 443.50 | 0.00 | 443.50 |
| expert down | 951.34 | 543.77 | 407.57 |
| stage1 routing | 393.33 | 0.00 | 393.33 |
| recur lanes large | 363.98 | 0.00 | 363.98 |
| tile2d | 308.72 | 0.00 | 308.72 |
| norm3072 | 212.89 | 0.00 | 212.89 |
| expert up | 595.68 | 389.90 | 205.78 |
| host | 181.36 | 0.00 | 181.36 |
| open projections | 452.86 | 279.17 | 173.68 |
| latent down | 339.80 | 172.91 | 166.90 |
| attention output | 241.32 | 108.57 | 132.75 |
| ep | 125.34 | 0.00 | 125.34 |
| stage2 expert up | 253.92 | 154.84 | 99.08 |
| index projection | 86.56 | 15.51 | 71.05 |
| ffn down | 122.06 | 62.04 | 60.02 |
| vocabulary | 382.65 | 330.91 | 51.74 |
| embedding open | 20.54 | 0.00 | 20.54 |
