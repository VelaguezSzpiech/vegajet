# Nano fast · jointPathB · M 4 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 8.8352 ms, submit through join 8.6730 ms.
DERIVED scaling factor 0.904480 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 939.73 | 0.00 | 939.73 |
| ffn up | 805.57 | 205.75 | 599.82 |
| combined projections | 1250.52 | 714.81 | 535.71 |
| attention | 466.30 | 0.00 | 466.30 |
| stage1 routing | 397.37 | 0.00 | 397.37 |
| expert up | 782.56 | 388.49 | 394.06 |
| expert down | 932.60 | 544.69 | 387.91 |
| recur lanes large | 357.60 | 0.00 | 357.60 |
| norm3072 | 219.61 | 0.00 | 219.61 |
| index | 217.52 | 0.00 | 217.52 |
| latent down | 342.70 | 171.45 | 171.25 |
| collapse | 164.05 | 0.00 | 164.05 |
| host | 162.21 | 0.00 | 162.21 |
| fold down | 154.49 | 0.00 | 154.49 |
| attention output | 248.61 | 108.57 | 140.04 |
| collapse ep | 119.07 | 0.00 | 119.07 |
| open projections | 390.75 | 279.17 | 111.57 |
| stage2 expert up | 253.05 | 155.68 | 97.36 |
| index projection | 89.54 | 15.51 | 74.03 |
| vocabulary | 389.29 | 330.91 | 58.37 |
| ffn down | 116.47 | 62.04 | 54.43 |
| embedding open | 20.62 | 0.00 | 20.62 |
| ep | 15.00 | 0.00 | 15.00 |
