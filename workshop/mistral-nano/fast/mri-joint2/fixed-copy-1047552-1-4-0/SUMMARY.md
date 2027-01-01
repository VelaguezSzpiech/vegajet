# Nano fast · joint2 · M 4 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 11.3202 ms, submit through join 11.1225 ms.
DERIVED scaling factor 0.893153 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1557.38 | 0.00 | 1557.38 |
| exchange mix | 887.46 | 0.00 | 887.46 |
| ffn up | 921.92 | 204.90 | 717.03 |
| stage1 routing | 688.11 | 0.00 | 688.11 |
| recur lanes large | 630.20 | 0.00 | 630.20 |
| combined projections | 1258.81 | 713.84 | 544.97 |
| collapse | 535.77 | 0.00 | 535.77 |
| attention | 483.39 | 0.00 | 483.39 |
| expert down | 1002.28 | 520.55 | 481.74 |
| tile2d | 316.93 | 0.00 | 316.93 |
| expert up | 578.68 | 370.88 | 207.80 |
| norm3072 | 202.73 | 0.00 | 202.73 |
| host | 197.74 | 0.00 | 197.74 |
| open projections | 448.77 | 279.17 | 169.59 |
| latent down | 335.79 | 171.82 | 163.97 |
| attention output | 248.42 | 108.57 | 139.85 |
| ep | 129.97 | 0.00 | 129.97 |
| stage2 expert up | 250.00 | 148.39 | 101.61 |
| index projection | 85.75 | 15.51 | 70.25 |
| ffn down | 120.42 | 62.04 | 58.38 |
| vocabulary | 382.34 | 330.91 | 51.43 |
| group | 36.89 | 0.00 | 36.89 |
| embedding open | 20.46 | 0.00 | 20.46 |
