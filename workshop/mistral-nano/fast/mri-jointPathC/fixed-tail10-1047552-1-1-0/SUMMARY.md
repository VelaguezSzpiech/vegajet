# Nano fast · jointPathC · M 1 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 7.4318 ms, submit through join 7.2966 ms.
DERIVED scaling factor 0.885773 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| row mix i8 | 792.50 | 0.00 | 792.50 |
| index | 754.64 | 0.00 | 754.64 |
| ffn up | 820.20 | 206.59 | 613.61 |
| attention | 465.82 | 0.00 | 465.82 |
| combined projections | 1177.92 | 712.88 | 465.05 |
| expert down | 497.80 | 180.09 | 317.72 |
| tail quick | 266.71 | 0.00 | 266.71 |
| norm3072 | 233.50 | 0.00 | 233.50 |
| expert up | 362.14 | 129.05 | 233.09 |
| host | 135.15 | 0.00 | 135.15 |
| ep | 128.44 | 0.00 | 128.44 |
| open projections | 403.53 | 279.17 | 124.36 |
| latent down | 287.19 | 171.94 | 115.25 |
| attention output | 219.58 | 108.57 | 111.01 |
| quick row | 109.15 | 0.00 | 109.15 |
| solo down | 84.33 | 0.00 | 84.33 |
| stage2 expert up | 132.25 | 51.65 | 80.60 |
| index projection | 84.48 | 15.51 | 68.97 |
| ffn down | 101.08 | 62.04 | 39.05 |
| vocabulary | 362.97 | 330.91 | 32.05 |
| embedding open | 12.39 | 0.00 | 12.39 |
