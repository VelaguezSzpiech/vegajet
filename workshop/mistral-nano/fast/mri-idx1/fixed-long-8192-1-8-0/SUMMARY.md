# Nano fast · idx1 · M 8 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 13.0545 ms, submit through join 12.7184 ms.
DERIVED scaling factor 0.911429 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 1297.33 | 0.00 | 1297.33 |
| recur lanes large | 1085.22 | 0.00 | 1085.22 |
| stage1 routing | 1046.14 | 0.00 | 1046.14 |
| attention | 799.03 | 0.00 | 799.03 |
| ffn up | 968.48 | 205.14 | 763.34 |
| combined projections | 1470.39 | 714.81 | 755.58 |
| expert down | 1507.90 | 910.66 | 597.24 |
| collapse | 539.31 | 0.00 | 539.31 |
| tile2d | 366.03 | 0.00 | 366.03 |
| host | 336.06 | 0.00 | 336.06 |
| expert up | 892.65 | 647.57 | 245.08 |
| index | 243.75 | 0.00 | 243.75 |
| norm3072 | 205.65 | 0.00 | 205.65 |
| open projections | 477.59 | 279.17 | 198.41 |
| latent down | 354.29 | 172.30 | 181.99 |
| attention output | 250.72 | 108.57 | 142.15 |
| ep | 131.10 | 0.00 | 131.10 |
| stage2 expert up | 373.58 | 261.79 | 111.79 |
| vocabulary | 427.17 | 330.91 | 96.25 |
| index projection | 84.73 | 15.51 | 69.22 |
| ffn down | 129.57 | 62.04 | 67.53 |
| group | 36.27 | 0.00 | 36.27 |
| embedding open | 31.54 | 0.00 | 31.54 |
