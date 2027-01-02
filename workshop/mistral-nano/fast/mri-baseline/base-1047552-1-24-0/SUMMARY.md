# Nano fast · baseline · M 24 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 29.8947 ms, submit through join 29.5761 ms.
DERIVED scaling factor 0.951034 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 5961.54 | 0.00 | 5961.54 |
| combined projections | 4186.64 | 1166.41 | 3020.23 |
| recur lanes large | 3016.75 | 0.00 | 3016.75 |
| stage1 routing | 2615.04 | 0.00 | 2615.04 |
| row mix | 2595.87 | 0.00 | 2595.87 |
| expert down | 3783.82 | 1752.77 | 2031.05 |
| ffn up | 1490.76 | 142.62 | 1348.15 |
| expert up | 2216.21 | 1260.40 | 955.81 |
| full chunk | 615.59 | 0.00 | 615.59 |
| collapse | 515.38 | 0.00 | 515.38 |
| host | 318.58 | 0.00 | 318.58 |
| open projections | 503.93 | 186.12 | 317.82 |
| stage2 expert up | 759.46 | 492.37 | 267.09 |
| vocabulary | 590.67 | 330.91 | 259.75 |
| norm3072 | 224.10 | 0.00 | 224.10 |
| ep | 141.29 | 0.00 | 141.29 |
| attention | 95.60 | 0.00 | 95.60 |
| attention output | 146.99 | 62.04 | 84.95 |
| embedding open | 78.44 | 0.00 | 78.44 |
| group | 38.04 | 0.00 | 38.04 |
