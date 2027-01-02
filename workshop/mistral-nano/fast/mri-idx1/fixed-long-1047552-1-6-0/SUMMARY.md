# Nano fast · idx1 · M 6 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 13.3573 ms, submit through join 13.1315 ms.
DERIVED scaling factor 0.921340 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1998.53 | 0.00 | 1998.53 |
| exchange mix | 1143.97 | 0.00 | 1143.97 |
| stage1 routing | 886.70 | 0.00 | 886.70 |
| recur lanes large | 884.15 | 0.00 | 884.15 |
| ffn up | 980.75 | 206.23 | 774.52 |
| combined projections | 1420.67 | 709.97 | 710.70 |
| collapse | 543.04 | 0.00 | 543.04 |
| attention | 514.37 | 0.00 | 514.37 |
| expert down | 1200.84 | 693.21 | 507.63 |
| tile2d | 360.39 | 0.00 | 360.39 |
| expert up | 749.27 | 499.86 | 249.41 |
| host | 225.74 | 0.00 | 225.74 |
| norm3072 | 208.63 | 0.00 | 208.63 |
| open projections | 478.14 | 279.17 | 198.96 |
| latent down | 370.08 | 172.55 | 197.54 |
| attention output | 250.97 | 108.57 | 142.41 |
| ep | 132.16 | 0.00 | 132.16 |
| stage2 expert up | 310.31 | 193.76 | 116.55 |
| vocabulary | 415.19 | 330.91 | 84.28 |
| index projection | 93.42 | 15.51 | 77.91 |
| ffn down | 126.74 | 62.04 | 64.70 |
| group | 36.85 | 0.00 | 36.85 |
| embedding open | 26.35 | 0.00 | 26.35 |
