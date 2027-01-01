# Nano fast · baseline · M 3 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 11.9136 ms, submit through join 11.6133 ms.
DERIVED scaling factor 0.913810 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 2592.37 | 0.00 | 2592.37 |
| combined projections | 2406.90 | 1165.81 | 1241.10 |
| exchange mix | 814.42 | 0.00 | 814.42 |
| ffn up | 812.08 | 144.07 | 668.01 |
| stage1 routing | 605.64 | 0.00 | 605.64 |
| recur lanes large | 520.58 | 0.00 | 520.58 |
| attention | 466.88 | 0.00 | 466.88 |
| expert down | 850.54 | 422.60 | 427.94 |
| expert up | 727.54 | 306.69 | 420.85 |
| host | 300.26 | 0.00 | 300.26 |
| collapse | 299.11 | 0.00 | 299.11 |
| norm3072 | 209.96 | 0.00 | 209.96 |
| open projections | 370.86 | 186.12 | 184.74 |
| ep | 130.31 | 0.00 | 130.31 |
| stage2 expert up | 214.85 | 114.29 | 100.56 |
| attention output | 138.75 | 62.04 | 76.71 |
| vocabulary | 398.46 | 330.91 | 67.54 |
| group | 36.19 | 0.00 | 36.19 |
| embedding open | 17.87 | 0.00 | 17.87 |
