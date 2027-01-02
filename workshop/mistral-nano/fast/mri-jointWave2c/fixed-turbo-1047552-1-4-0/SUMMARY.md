# Nano fast · jointWave2c · M 4 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 10.5328 ms, submit through join 10.3600 ms.
DERIVED scaling factor 0.896630 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1566.88 | 0.00 | 1566.88 |
| row mix i8 | 850.84 | 0.00 | 850.84 |
| ffn up | 939.92 | 205.50 | 734.42 |
| combined projections | 1210.89 | 714.81 | 496.08 |
| attention | 485.70 | 0.00 | 485.70 |
| collapse | 440.58 | 0.00 | 440.58 |
| expert down | 949.88 | 519.90 | 429.98 |
| stage1 routing | 396.76 | 0.00 | 396.76 |
| recur lanes large | 365.97 | 0.00 | 365.97 |
| tile2d | 310.00 | 0.00 | 310.00 |
| expert up | 588.61 | 372.54 | 216.07 |
| norm3072 | 215.12 | 0.00 | 215.12 |
| latent down | 347.01 | 172.55 | 174.46 |
| host | 172.84 | 0.00 | 172.84 |
| open projections | 451.91 | 279.17 | 172.74 |
| attention output | 242.17 | 108.57 | 133.61 |
| ep | 125.28 | 0.00 | 125.28 |
| stage2 expert up | 253.52 | 148.28 | 105.24 |
| index projection | 87.10 | 15.51 | 71.59 |
| ffn down | 124.25 | 62.04 | 62.21 |
| vocabulary | 386.05 | 330.91 | 55.14 |
| embedding open | 21.52 | 0.00 | 21.52 |
