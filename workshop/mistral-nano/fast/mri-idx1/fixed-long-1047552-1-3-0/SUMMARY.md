# Nano fast · idx1 · M 3 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 10.3046 ms, submit through join 10.0799 ms.
DERIVED scaling factor 0.883579 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1115.50 | 0.00 | 1115.50 |
| exchange mix | 846.29 | 0.00 | 846.29 |
| ffn up | 909.41 | 206.71 | 702.70 |
| stage1 routing | 594.51 | 0.00 | 594.51 |
| collapse | 540.89 | 0.00 | 540.89 |
| recur lanes large | 526.83 | 0.00 | 526.83 |
| combined projections | 1220.68 | 713.84 | 506.84 |
| attention | 453.06 | 0.00 | 453.06 |
| expert down | 844.98 | 421.52 | 423.46 |
| tile2d | 319.54 | 0.00 | 319.54 |
| host | 224.75 | 0.00 | 224.75 |
| norm3072 | 203.15 | 0.00 | 203.15 |
| expert up | 501.55 | 307.72 | 193.83 |
| latent down | 348.98 | 172.30 | 176.68 |
| open projections | 417.72 | 279.17 | 138.55 |
| attention output | 245.56 | 108.57 | 137.00 |
| ep | 133.00 | 0.00 | 133.00 |
| stage2 expert up | 211.53 | 114.83 | 96.69 |
| index projection | 90.44 | 15.51 | 74.93 |
| ffn down | 120.24 | 62.04 | 58.20 |
| vocabulary | 381.60 | 330.91 | 50.69 |
| group | 37.36 | 0.00 | 37.36 |
| embedding open | 17.04 | 0.00 | 17.04 |
