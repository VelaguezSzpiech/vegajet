# Nano fast · baseline · M 8 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 12.9622 ms, submit through join 12.7215 ms.
DERIVED scaling factor 0.915278 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| combined projections | 2696.23 | 1166.29 | 1529.94 |
| exchange mix | 1326.38 | 0.00 | 1326.38 |
| recur lanes large | 1067.87 | 0.00 | 1067.87 |
| stage1 routing | 1037.49 | 0.00 | 1037.49 |
| attention | 803.28 | 0.00 | 803.28 |
| ffn up | 828.88 | 142.98 | 685.90 |
| expert down | 1507.46 | 910.66 | 596.80 |
| expert up | 1123.16 | 647.53 | 475.63 |
| collapse | 312.66 | 0.00 | 312.66 |
| index | 245.40 | 0.00 | 245.40 |
| host | 240.70 | 0.00 | 240.70 |
| open projections | 416.71 | 186.12 | 230.59 |
| norm3072 | 207.59 | 0.00 | 207.59 |
| ep | 131.29 | 0.00 | 131.29 |
| stage2 expert up | 374.31 | 262.47 | 111.84 |
| vocabulary | 435.67 | 330.91 | 104.76 |
| attention output | 139.38 | 62.04 | 77.34 |
| group | 35.92 | 0.00 | 35.92 |
| embedding open | 31.78 | 0.00 | 31.78 |
