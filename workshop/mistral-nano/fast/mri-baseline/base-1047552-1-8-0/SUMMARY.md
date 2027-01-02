# Nano fast · baseline · M 8 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 16.7420 ms, submit through join 16.4318 ms.
DERIVED scaling factor 0.932207 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 3741.36 | 0.00 | 3741.36 |
| combined projections | 2733.38 | 1166.41 | 1566.97 |
| exchange mix | 1332.79 | 0.00 | 1332.79 |
| recur lanes large | 1089.23 | 0.00 | 1089.23 |
| stage1 routing | 1058.88 | 0.00 | 1058.88 |
| attention | 853.01 | 0.00 | 853.01 |
| ffn up | 865.05 | 142.62 | 722.43 |
| expert down | 1521.14 | 871.28 | 649.85 |
| expert up | 1127.75 | 622.77 | 504.98 |
| collapse | 318.48 | 0.00 | 318.48 |
| host | 310.22 | 0.00 | 310.22 |
| open projections | 417.67 | 186.12 | 231.55 |
| norm3072 | 212.21 | 0.00 | 212.21 |
| ep | 134.24 | 0.00 | 134.24 |
| stage2 expert up | 369.60 | 248.95 | 120.65 |
| vocabulary | 445.04 | 330.91 | 114.12 |
| attention output | 142.14 | 62.04 | 80.10 |
| group | 36.92 | 0.00 | 36.92 |
| embedding open | 32.93 | 0.00 | 32.93 |
