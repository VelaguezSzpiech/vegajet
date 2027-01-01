# Nano fast · baseline · M 3 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 9.2864 ms, submit through join 9.0880 ms.
DERIVED scaling factor 0.900362 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| combined projections | 2363.85 | 1166.41 | 1197.43 |
| exchange mix | 797.54 | 0.00 | 797.54 |
| ffn up | 795.45 | 143.95 | 651.50 |
| stage1 routing | 595.97 | 0.00 | 595.97 |
| recur lanes large | 512.92 | 0.00 | 512.92 |
| attention | 451.01 | 0.00 | 451.01 |
| expert down | 842.81 | 437.34 | 405.47 |
| expert up | 714.49 | 313.00 | 401.49 |
| collapse | 295.71 | 0.00 | 295.71 |
| index | 213.78 | 0.00 | 213.78 |
| norm3072 | 206.44 | 0.00 | 206.44 |
| host | 198.35 | 0.00 | 198.35 |
| open projections | 366.88 | 186.12 | 180.76 |
| ep | 128.54 | 0.00 | 128.54 |
| stage2 expert up | 218.61 | 123.55 | 95.05 |
| attention output | 136.10 | 62.04 | 74.06 |
| vocabulary | 394.21 | 330.91 | 63.30 |
| group | 36.01 | 0.00 | 36.01 |
| embedding open | 17.72 | 0.00 | 17.72 |
