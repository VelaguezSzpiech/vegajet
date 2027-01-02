# Nano fast · idx2b · M 8 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 13.0094 ms, submit through join 12.7619 ms.
DERIVED scaling factor 0.900885 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 1345.53 | 0.00 | 1345.53 |
| recur lanes large | 1054.86 | 0.00 | 1054.86 |
| stage1 routing | 1039.62 | 0.00 | 1039.62 |
| attention | 792.17 | 0.00 | 792.17 |
| ffn up | 995.69 | 204.90 | 790.80 |
| combined projections | 1453.88 | 714.81 | 739.07 |
| expert down | 1505.92 | 909.52 | 596.40 |
| collapse | 547.09 | 0.00 | 547.09 |
| tile2d | 374.48 | 0.00 | 374.48 |
| host | 247.55 | 0.00 | 247.55 |
| expert up | 892.85 | 648.19 | 244.66 |
| index | 242.66 | 0.00 | 242.66 |
| norm3072 | 207.20 | 0.00 | 207.20 |
| latent down | 366.73 | 172.55 | 194.19 |
| open projections | 472.78 | 279.17 | 193.61 |
| attention output | 253.62 | 108.57 | 145.05 |
| ep | 132.07 | 0.00 | 132.07 |
| stage2 expert up | 374.30 | 262.47 | 111.83 |
| vocabulary | 428.97 | 330.91 | 98.05 |
| index projection | 85.80 | 15.51 | 70.29 |
| ffn down | 127.89 | 62.04 | 65.85 |
| group | 36.40 | 0.00 | 36.40 |
| embedding open | 31.35 | 0.00 | 31.35 |
