# Nano fast · jointPathC · M 4 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 8.7904 ms, submit through join 8.6185 ms.
DERIVED scaling factor 0.897171 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| row mix i8 | 860.91 | 0.00 | 860.91 |
| ffn up | 945.88 | 205.38 | 740.50 |
| combined projections | 1222.32 | 712.88 | 509.44 |
| attention | 461.95 | 0.00 | 461.95 |
| stage1 routing | 433.13 | 0.00 | 433.13 |
| recur lanes large | 355.99 | 0.00 | 355.99 |
| expert down | 881.63 | 544.58 | 337.05 |
| expert up | 718.60 | 385.89 | 332.71 |
| norm3072 | 235.50 | 0.00 | 235.50 |
| index | 216.49 | 0.00 | 216.49 |
| host | 171.88 | 0.00 | 171.88 |
| latent down | 344.13 | 172.67 | 171.46 |
| collapse | 169.24 | 0.00 | 169.24 |
| fold down | 154.35 | 0.00 | 154.35 |
| attention output | 250.53 | 108.57 | 141.96 |
| collapse ep | 119.25 | 0.00 | 119.25 |
| open projections | 390.35 | 279.17 | 111.18 |
| stage2 expert up | 227.22 | 155.60 | 71.62 |
| index projection | 86.83 | 15.51 | 71.32 |
| ffn down | 121.58 | 62.04 | 59.55 |
| vocabulary | 387.36 | 330.91 | 56.45 |
| embedding open | 20.68 | 0.00 | 20.68 |
| ep | 14.55 | 0.00 | 14.55 |
