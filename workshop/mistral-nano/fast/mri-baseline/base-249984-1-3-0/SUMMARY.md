# Nano fast · baseline · M 3 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 9.5791 ms, submit through join 9.2895 ms.
DERIVED scaling factor 0.899525 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| combined projections | 2368.20 | 1166.53 | 1201.66 |
| exchange mix | 775.50 | 0.00 | 775.50 |
| ffn up | 803.49 | 143.83 | 659.66 |
| stage1 routing | 597.90 | 0.00 | 597.90 |
| recur lanes large | 512.59 | 0.00 | 512.59 |
| attention | 455.48 | 0.00 | 455.48 |
| expert up | 724.51 | 318.56 | 405.95 |
| expert down | 847.89 | 442.06 | 405.84 |
| index | 388.59 | 0.00 | 388.59 |
| collapse | 295.22 | 0.00 | 295.22 |
| host | 289.60 | 0.00 | 289.60 |
| norm3072 | 206.39 | 0.00 | 206.39 |
| open projections | 368.73 | 186.12 | 182.62 |
| ep | 128.27 | 0.00 | 128.27 |
| stage2 expert up | 217.72 | 121.59 | 96.13 |
| vocabulary | 408.78 | 330.91 | 77.87 |
| attention output | 136.80 | 62.04 | 74.76 |
| group | 35.80 | 0.00 | 35.80 |
| embedding open | 17.63 | 0.00 | 17.63 |
