# Nano fast · baseline · M 4 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 10.0013 ms, submit through join 9.7730 ms.
DERIVED scaling factor 0.903860 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| combined projections | 2417.43 | 1166.90 | 1250.53 |
| exchange mix | 894.39 | 0.00 | 894.39 |
| stage1 routing | 687.15 | 0.00 | 687.15 |
| ffn up | 787.48 | 143.10 | 644.38 |
| recur lanes large | 621.21 | 0.00 | 621.21 |
| attention | 468.78 | 0.00 | 468.78 |
| expert down | 981.99 | 554.90 | 427.09 |
| expert up | 824.54 | 399.40 | 425.14 |
| collapse | 304.28 | 0.00 | 304.28 |
| host | 228.24 | 0.00 | 228.24 |
| index | 218.88 | 0.00 | 218.88 |
| open projections | 391.77 | 186.12 | 205.65 |
| norm3072 | 205.07 | 0.00 | 205.07 |
| ep | 130.19 | 0.00 | 130.19 |
| stage2 expert up | 254.64 | 154.96 | 99.68 |
| attention output | 136.19 | 62.04 | 74.15 |
| vocabulary | 391.30 | 330.91 | 60.39 |
| group | 37.17 | 0.00 | 37.17 |
| embedding open | 20.57 | 0.00 | 20.57 |
