# Nano fast · jointWave1 · M 4 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 9.0407 ms, submit through join 8.8815 ms.
DERIVED scaling factor 0.895771 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 914.90 | 0.00 | 914.90 |
| ffn up | 817.83 | 205.62 | 612.20 |
| combined projections | 1235.65 | 714.81 | 520.84 |
| attention | 463.47 | 0.00 | 463.47 |
| collapse | 437.18 | 0.00 | 437.18 |
| stage1 routing | 395.56 | 0.00 | 395.56 |
| expert down | 922.80 | 544.69 | 378.11 |
| recur lanes large | 345.35 | 0.00 | 345.35 |
| tile2d | 310.78 | 0.00 | 310.78 |
| index | 216.02 | 0.00 | 216.02 |
| norm3072 | 215.46 | 0.00 | 215.46 |
| expert up | 589.26 | 388.49 | 200.77 |
| open projections | 451.16 | 279.17 | 171.98 |
| host | 159.14 | 0.00 | 159.14 |
| latent down | 329.79 | 172.06 | 157.73 |
| attention output | 242.77 | 108.57 | 134.20 |
| ep | 126.77 | 0.00 | 126.77 |
| stage2 expert up | 252.43 | 156.20 | 96.23 |
| index projection | 87.45 | 15.51 | 71.94 |
| ffn down | 123.25 | 62.04 | 61.21 |
| vocabulary | 383.27 | 330.91 | 52.36 |
| embedding open | 20.36 | 0.00 | 20.36 |
