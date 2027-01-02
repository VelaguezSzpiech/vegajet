# Nano fast · jointPathB · M 1 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 6.6490 ms, submit through join 6.5236 ms.
DERIVED scaling factor 0.887908 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 676.98 | 0.00 | 676.98 |
| ffn up | 805.74 | 206.96 | 598.78 |
| combined projections | 1195.16 | 714.81 | 480.35 |
| attention | 454.30 | 0.00 | 454.30 |
| quick row | 318.00 | 0.00 | 318.00 |
| expert down | 449.52 | 182.21 | 267.31 |
| expert up | 377.49 | 129.50 | 247.99 |
| norm3072 | 209.23 | 0.00 | 209.23 |
| index | 205.82 | 0.00 | 205.82 |
| host | 125.39 | 0.00 | 125.39 |
| ep | 123.29 | 0.00 | 123.29 |
| open projections | 399.05 | 279.17 | 119.88 |
| attention output | 216.77 | 107.60 | 109.17 |
| latent down | 276.58 | 172.30 | 104.27 |
| solo down | 83.97 | 0.00 | 83.97 |
| stage2 expert up | 133.91 | 51.65 | 82.26 |
| index projection | 85.12 | 15.51 | 69.61 |
| ffn down | 101.15 | 62.04 | 39.11 |
| group | 35.47 | 0.00 | 35.47 |
| vocabulary | 364.31 | 330.79 | 33.52 |
| embedding open | 11.77 | 0.00 | 11.77 |
