# Nano fast · jointPathC · M 4 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 9.3604 ms, submit through join 9.1833 ms.
DERIVED scaling factor 0.898166 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| row mix i8 | 829.97 | 0.00 | 829.97 |
| index | 818.79 | 0.00 | 818.79 |
| ffn up | 931.55 | 205.50 | 726.05 |
| combined projections | 1223.93 | 714.81 | 509.11 |
| attention | 468.83 | 0.00 | 468.83 |
| stage1 routing | 432.10 | 0.00 | 432.10 |
| recur lanes large | 357.00 | 0.00 | 357.00 |
| expert down | 885.22 | 547.35 | 337.87 |
| expert up | 721.12 | 388.55 | 332.57 |
| norm3072 | 235.89 | 0.00 | 235.89 |
| host | 177.05 | 0.00 | 177.05 |
| latent down | 346.93 | 172.91 | 174.02 |
| collapse | 164.72 | 0.00 | 164.72 |
| fold down | 153.63 | 0.00 | 153.63 |
| attention output | 247.40 | 108.57 | 138.84 |
| collapse ep | 117.52 | 0.00 | 117.52 |
| open projections | 391.27 | 279.17 | 112.09 |
| stage2 expert up | 227.33 | 155.98 | 71.35 |
| index projection | 86.52 | 15.51 | 71.01 |
| ffn down | 120.94 | 62.04 | 58.90 |
| vocabulary | 387.23 | 330.91 | 56.32 |
| embedding open | 20.89 | 0.00 | 20.89 |
| ep | 14.53 | 0.00 | 14.53 |
