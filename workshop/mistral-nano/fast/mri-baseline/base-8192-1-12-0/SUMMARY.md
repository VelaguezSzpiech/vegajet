# Nano fast · baseline · M 12 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 15.1720 ms, submit through join 14.9688 ms.
DERIVED scaling factor 0.916150 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| combined projections | 3010.32 | 1165.44 | 1844.88 |
| row mix | 1569.04 | 0.00 | 1569.04 |
| recur lanes large | 1529.02 | 0.00 | 1529.02 |
| stage1 routing | 1411.86 | 0.00 | 1411.86 |
| ffn up | 1006.67 | 142.50 | 864.17 |
| expert down | 2064.89 | 1222.30 | 842.59 |
| expert up | 1387.05 | 867.19 | 519.86 |
| full chunk | 368.18 | 0.00 | 368.18 |
| collapse | 336.26 | 0.00 | 336.26 |
| index | 270.41 | 0.00 | 270.41 |
| open projections | 443.60 | 186.12 | 257.48 |
| norm3072 | 209.76 | 0.00 | 209.76 |
| host | 203.20 | 0.00 | 203.20 |
| vocabulary | 467.20 | 330.91 | 136.29 |
| ep | 132.29 | 0.00 | 132.29 |
| stage2 expert up | 478.74 | 355.11 | 123.63 |
| attention output | 140.06 | 62.04 | 78.02 |
| attention | 62.48 | 0.00 | 62.48 |
| embedding open | 43.50 | 0.00 | 43.50 |
| group | 37.45 | 0.00 | 37.45 |
