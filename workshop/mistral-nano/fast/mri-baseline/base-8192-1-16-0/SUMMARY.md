# Nano fast · baseline · M 16 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 17.9055 ms, submit through join 17.7077 ms.
DERIVED scaling factor 0.930633 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| recur lanes large | 2003.50 | 0.00 | 2003.50 |
| combined projections | 3159.98 | 1164.47 | 1995.51 |
| row mix | 1898.60 | 0.00 | 1898.60 |
| stage1 routing | 1792.88 | 0.00 | 1792.88 |
| expert down | 2670.80 | 1441.15 | 1229.65 |
| ffn up | 1140.73 | 142.62 | 998.12 |
| expert up | 1628.05 | 1021.22 | 606.83 |
| full chunk | 470.68 | 0.00 | 470.68 |
| index | 406.43 | 0.00 | 406.43 |
| collapse | 362.98 | 0.00 | 362.98 |
| open projections | 436.17 | 186.12 | 250.05 |
| norm3072 | 209.24 | 0.00 | 209.24 |
| host | 197.79 | 0.00 | 197.79 |
| vocabulary | 515.53 | 330.91 | 184.62 |
| stage2 expert up | 570.44 | 420.73 | 149.71 |
| ep | 139.11 | 0.00 | 139.11 |
| attention output | 141.49 | 62.04 | 79.45 |
| attention | 68.61 | 0.00 | 68.61 |
| embedding open | 55.21 | 0.00 | 55.21 |
| group | 37.30 | 0.00 | 37.30 |
