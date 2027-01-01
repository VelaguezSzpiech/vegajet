# Nano fast · jointPathC · M 4 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 9.5290 ms, submit through join 9.3659 ms.
DERIVED scaling factor 0.900974 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 993.23 | 0.00 | 993.23 |
| row mix i8 | 844.73 | 0.00 | 844.73 |
| ffn up | 928.60 | 205.38 | 723.22 |
| combined projections | 1222.61 | 714.81 | 507.80 |
| attention | 486.42 | 0.00 | 486.42 |
| stage1 routing | 436.31 | 0.00 | 436.31 |
| recur lanes large | 357.30 | 0.00 | 357.30 |
| expert up | 714.75 | 372.02 | 342.73 |
| expert down | 860.19 | 522.06 | 338.13 |
| norm3072 | 235.09 | 0.00 | 235.09 |
| latent down | 354.53 | 173.03 | 181.50 |
| collapse | 163.81 | 0.00 | 163.81 |
| host | 163.01 | 0.00 | 163.01 |
| fold down | 154.15 | 0.00 | 154.15 |
| attention output | 246.01 | 108.57 | 137.45 |
| collapse ep | 117.74 | 0.00 | 117.74 |
| open projections | 389.83 | 279.17 | 110.66 |
| stage2 expert up | 230.14 | 147.73 | 82.41 |
| index projection | 87.05 | 15.51 | 71.54 |
| ffn down | 119.41 | 62.04 | 57.37 |
| vocabulary | 387.48 | 330.91 | 56.57 |
| embedding open | 21.44 | 0.00 | 21.44 |
| ep | 15.11 | 0.00 | 15.11 |
