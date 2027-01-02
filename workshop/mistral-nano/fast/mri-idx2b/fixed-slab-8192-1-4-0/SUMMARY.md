# Nano fast · idx2b · M 4 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 10.0462 ms, submit through join 9.7865 ms.
DERIVED scaling factor 0.899243 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 915.86 | 0.00 | 915.86 |
| ffn up | 887.80 | 205.50 | 682.30 |
| stage1 routing | 681.81 | 0.00 | 681.81 |
| recur lanes large | 642.67 | 0.00 | 642.67 |
| combined projections | 1289.26 | 714.81 | 574.45 |
| collapse | 525.81 | 0.00 | 525.81 |
| attention | 463.83 | 0.00 | 463.83 |
| expert down | 978.12 | 553.98 | 424.15 |
| tile2d | 314.56 | 0.00 | 314.56 |
| host | 259.70 | 0.00 | 259.70 |
| index | 217.19 | 0.00 | 217.19 |
| norm3072 | 204.02 | 0.00 | 204.02 |
| expert up | 599.62 | 399.40 | 200.21 |
| open projections | 458.18 | 279.17 | 179.01 |
| latent down | 330.99 | 171.45 | 159.54 |
| attention output | 245.67 | 108.57 | 137.11 |
| ep | 125.86 | 0.00 | 125.86 |
| stage2 expert up | 252.76 | 155.49 | 97.26 |
| index projection | 83.77 | 15.51 | 68.26 |
| ffn down | 122.58 | 62.04 | 60.55 |
| vocabulary | 388.72 | 330.91 | 57.81 |
| group | 36.80 | 0.00 | 36.80 |
| embedding open | 20.61 | 0.00 | 20.61 |
