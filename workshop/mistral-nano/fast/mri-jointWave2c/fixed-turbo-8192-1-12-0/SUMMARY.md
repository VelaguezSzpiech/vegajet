# Nano fast · jointWave2c · M 12 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 12.9580 ms, submit through join 12.7376 ms.
DERIVED scaling factor 0.934119 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| row mix i8 | 1219.72 | 0.00 | 1219.72 |
| combined projections | 1673.58 | 714.81 | 958.77 |
| ffn up | 1095.83 | 204.53 | 891.30 |
| recur lanes large | 775.43 | 0.00 | 775.43 |
| expert down | 1899.46 | 1130.41 | 769.05 |
| collapse | 580.29 | 0.00 | 580.29 |
| stage1 routing | 421.35 | 0.00 | 421.35 |
| tile2d | 397.24 | 0.00 | 397.24 |
| full chunk | 371.36 | 0.00 | 371.36 |
| expert up | 1111.81 | 805.75 | 306.07 |
| index | 278.37 | 0.00 | 278.37 |
| latent down | 446.41 | 172.30 | 274.11 |
| open projections | 534.50 | 279.17 | 255.33 |
| host | 220.33 | 0.00 | 220.33 |
| norm3072 | 216.06 | 0.00 | 216.06 |
| attention output | 270.92 | 108.57 | 162.35 |
| vocabulary | 480.47 | 330.91 | 149.56 |
| stage2 expert up | 460.97 | 324.67 | 136.30 |
| ep | 130.81 | 0.00 | 130.81 |
| ffn down | 139.27 | 62.04 | 77.23 |
| index projection | 89.08 | 15.51 | 73.57 |
| attention | 62.51 | 0.00 | 62.51 |
| embedding open | 44.30 | 0.00 | 44.30 |
| group | 37.89 | 0.00 | 37.89 |
