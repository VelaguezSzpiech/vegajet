# Nano fast · baseline · M 8 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 13.6018 ms, submit through join 13.3137 ms.
DERIVED scaling factor 0.912377 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| combined projections | 2683.55 | 1164.47 | 1519.08 |
| exchange mix | 1319.73 | 0.00 | 1319.73 |
| recur lanes large | 1065.36 | 0.00 | 1065.36 |
| stage1 routing | 1038.03 | 0.00 | 1038.03 |
| attention | 827.12 | 0.00 | 827.12 |
| index | 798.07 | 0.00 | 798.07 |
| ffn up | 853.40 | 142.74 | 710.66 |
| expert down | 1508.16 | 913.43 | 594.73 |
| expert up | 1125.18 | 650.69 | 474.49 |
| collapse | 316.01 | 0.00 | 316.01 |
| host | 288.08 | 0.00 | 288.08 |
| open projections | 413.89 | 186.12 | 227.77 |
| norm3072 | 208.28 | 0.00 | 208.28 |
| ep | 131.60 | 0.00 | 131.60 |
| vocabulary | 443.78 | 330.91 | 112.87 |
| stage2 expert up | 372.98 | 260.67 | 112.31 |
| attention output | 140.25 | 62.04 | 78.21 |
| group | 36.42 | 0.00 | 36.42 |
| embedding open | 31.86 | 0.00 | 31.86 |
