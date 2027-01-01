# Nano fast · jointD5 · M 4 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 10.7619 ms, submit through join 10.5443 ms.
DERIVED scaling factor 0.898272 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1228.78 | 0.00 | 1228.78 |
| exchange mix | 908.46 | 0.00 | 908.46 |
| stage1 routing | 718.25 | 0.00 | 718.25 |
| ffn up | 899.68 | 204.66 | 695.03 |
| recur lanes large | 565.77 | 0.00 | 565.77 |
| combined projections | 1217.33 | 714.81 | 502.51 |
| attention | 466.48 | 0.00 | 466.48 |
| collapse | 444.30 | 0.00 | 444.30 |
| expert down | 937.08 | 544.26 | 392.82 |
| tile2d | 311.11 | 0.00 | 311.11 |
| host | 217.61 | 0.00 | 217.61 |
| norm3072 | 215.19 | 0.00 | 215.19 |
| expert up | 588.08 | 389.52 | 198.56 |
| open projections | 456.11 | 279.17 | 176.93 |
| latent down | 345.44 | 172.55 | 172.89 |
| attention output | 245.02 | 108.57 | 136.46 |
| ep | 127.99 | 0.00 | 127.99 |
| stage2 expert up | 255.90 | 154.33 | 101.57 |
| index projection | 84.09 | 15.51 | 68.58 |
| ffn down | 120.38 | 62.04 | 58.34 |
| vocabulary | 388.83 | 330.91 | 57.92 |
| embedding open | 20.06 | 0.00 | 20.06 |
