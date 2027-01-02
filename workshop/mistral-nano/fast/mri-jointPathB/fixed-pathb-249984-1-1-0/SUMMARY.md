# Nano fast · jointPathB · M 1 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 7.0925 ms, submit through join 6.9338 ms.
DERIVED scaling factor 0.887111 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 677.40 | 0.00 | 677.40 |
| index | 647.56 | 0.00 | 647.56 |
| ffn up | 797.23 | 206.35 | 590.88 |
| combined projections | 1190.46 | 714.81 | 475.64 |
| attention | 455.23 | 0.00 | 455.23 |
| quick row | 317.82 | 0.00 | 317.82 |
| expert up | 379.40 | 129.35 | 250.05 |
| expert down | 425.92 | 182.06 | 243.86 |
| norm3072 | 208.15 | 0.00 | 208.15 |
| host | 158.68 | 0.00 | 158.68 |
| ep | 122.58 | 0.00 | 122.58 |
| open projections | 399.96 | 279.17 | 120.78 |
| attention output | 217.67 | 108.57 | 109.11 |
| latent down | 279.77 | 172.06 | 107.71 |
| stage2 expert up | 135.73 | 51.35 | 84.38 |
| solo down | 83.84 | 0.00 | 83.84 |
| index projection | 84.17 | 15.51 | 68.66 |
| ffn down | 100.44 | 62.04 | 38.41 |
| group | 35.25 | 0.00 | 35.25 |
| vocabulary | 363.50 | 330.79 | 32.71 |
| embedding open | 11.77 | 0.00 | 11.77 |
