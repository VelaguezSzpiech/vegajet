# Nano fast · jointD5 · M 1 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 7.9981 ms, submit through join 7.7782 ms.
DERIVED scaling factor 0.866115 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 640.28 | 0.00 | 640.28 |
| exchange mix | 626.02 | 0.00 | 626.02 |
| ffn up | 760.68 | 206.59 | 554.09 |
| collapse | 503.66 | 0.00 | 503.66 |
| attention | 448.80 | 0.00 | 448.80 |
| stage1 routing | 409.44 | 0.00 | 409.44 |
| combined projections | 1101.95 | 713.84 | 388.11 |
| recur lanes large | 305.18 | 0.00 | 305.18 |
| tile2d | 261.30 | 0.00 | 261.30 |
| expert down | 437.11 | 180.85 | 256.27 |
| host | 219.97 | 0.00 | 219.97 |
| norm3072 | 200.63 | 0.00 | 200.63 |
| expert up | 299.47 | 129.65 | 169.82 |
| latent down | 310.22 | 172.18 | 138.04 |
| ep | 123.89 | 0.00 | 123.89 |
| attention output | 229.02 | 108.57 | 120.46 |
| open projections | 387.27 | 279.17 | 108.09 |
| stage2 expert up | 136.21 | 51.80 | 84.41 |
| index projection | 78.93 | 15.51 | 63.42 |
| ffn down | 114.29 | 62.04 | 52.25 |
| group | 35.86 | 0.00 | 35.86 |
| vocabulary | 356.33 | 330.91 | 25.42 |
| embedding open | 11.62 | 0.00 | 11.62 |
