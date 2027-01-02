# Nano fast · joint2 · M 8 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 15.2369 ms, submit through join 15.0434 ms.
DERIVED scaling factor 0.915757 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 2523.65 | 0.00 | 2523.65 |
| exchange mix | 1309.31 | 0.00 | 1309.31 |
| recur lanes large | 1109.99 | 0.00 | 1109.99 |
| stage1 routing | 1052.45 | 0.00 | 1052.45 |
| attention | 837.56 | 0.00 | 837.56 |
| ffn up | 987.71 | 205.14 | 782.57 |
| combined projections | 1449.78 | 712.88 | 736.90 |
| expert down | 1486.86 | 865.11 | 621.75 |
| collapse | 550.28 | 0.00 | 550.28 |
| tile2d | 370.28 | 0.00 | 370.28 |
| expert up | 870.26 | 619.75 | 250.51 |
| norm3072 | 211.11 | 0.00 | 211.11 |
| host | 193.52 | 0.00 | 193.52 |
| latent down | 362.15 | 172.79 | 189.36 |
| open projections | 464.40 | 279.17 | 185.22 |
| attention output | 254.58 | 108.57 | 146.01 |
| ep | 130.38 | 0.00 | 130.38 |
| stage2 expert up | 362.93 | 245.34 | 117.59 |
| vocabulary | 426.25 | 330.91 | 95.34 |
| index projection | 87.49 | 15.51 | 71.98 |
| ffn down | 127.50 | 62.04 | 65.46 |
| group | 36.67 | 0.00 | 36.67 |
| embedding open | 31.81 | 0.00 | 31.81 |
