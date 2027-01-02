# Nano fast · idx2b · M 24 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 25.3003 ms, submit through join 25.0028 ms.
DERIVED scaling factor 0.944215 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| recur lanes large | 2989.88 | 0.00 | 2989.88 |
| row mix | 2601.39 | 0.00 | 2601.39 |
| stage1 routing | 2592.82 | 0.00 | 2592.82 |
| expert down | 3793.82 | 1802.60 | 1991.22 |
| combined projections | 2612.57 | 714.81 | 1897.75 |
| index | 1471.13 | 0.00 | 1471.13 |
| ffn up | 1613.25 | 204.53 | 1408.71 |
| collapse | 804.13 | 0.00 | 804.13 |
| expert up | 1914.26 | 1280.10 | 634.16 |
| full chunk | 608.07 | 0.00 | 608.07 |
| tile2d | 379.54 | 0.00 | 379.54 |
| open projections | 610.64 | 279.17 | 331.47 |
| latent down | 500.43 | 171.58 | 328.86 |
| host | 297.53 | 0.00 | 297.53 |
| stage2 expert up | 787.40 | 522.49 | 264.91 |
| vocabulary | 581.26 | 330.91 | 250.35 |
| norm3072 | 219.10 | 0.00 | 219.10 |
| attention output | 294.82 | 108.57 | 186.25 |
| ep | 141.03 | 0.00 | 141.03 |
| ffn down | 180.69 | 62.04 | 118.65 |
| attention | 94.35 | 0.00 | 94.35 |
| index projection | 96.12 | 15.51 | 80.61 |
| embedding open | 78.97 | 0.00 | 78.97 |
| group | 37.13 | 0.00 | 37.13 |
