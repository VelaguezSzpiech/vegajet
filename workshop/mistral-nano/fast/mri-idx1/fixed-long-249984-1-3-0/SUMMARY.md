# Nano fast · idx1 · M 3 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 9.5402 ms, submit through join 9.2939 ms.
DERIVED scaling factor 0.890907 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 800.64 | 0.00 | 800.64 |
| ffn up | 910.15 | 206.35 | 703.80 |
| stage1 routing | 592.56 | 0.00 | 592.56 |
| recur lanes large | 526.56 | 0.00 | 526.56 |
| collapse | 522.46 | 0.00 | 522.46 |
| combined projections | 1232.48 | 714.81 | 517.67 |
| attention | 451.19 | 0.00 | 451.19 |
| expert down | 840.91 | 442.39 | 398.52 |
| index | 383.09 | 0.00 | 383.09 |
| tile2d | 313.92 | 0.00 | 313.92 |
| host | 246.26 | 0.00 | 246.26 |
| norm3072 | 204.34 | 0.00 | 204.34 |
| expert up | 507.85 | 319.77 | 188.09 |
| latent down | 338.54 | 171.94 | 166.61 |
| open projections | 419.76 | 279.17 | 140.59 |
| attention output | 245.82 | 108.57 | 137.25 |
| ep | 128.47 | 0.00 | 128.47 |
| stage2 expert up | 218.52 | 121.92 | 96.60 |
| index projection | 89.73 | 15.51 | 74.22 |
| vocabulary | 394.07 | 330.91 | 63.15 |
| ffn down | 119.45 | 62.04 | 57.41 |
| group | 36.21 | 0.00 | 36.21 |
| embedding open | 17.21 | 0.00 | 17.21 |
