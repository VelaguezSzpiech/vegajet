# Nano fast · joint2 · M 4 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 10.8100 ms, submit through join 10.6253 ms.
DERIVED scaling factor 0.904982 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 1237.92 | 0.00 | 1237.92 |
| exchange mix | 1013.81 | 0.00 | 1013.81 |
| combined projections | 1469.26 | 710.94 | 758.32 |
| stage1 routing | 727.62 | 0.00 | 727.62 |
| ffn up | 863.05 | 206.84 | 656.21 |
| recur lanes large | 577.34 | 0.00 | 577.34 |
| attention | 473.76 | 0.00 | 473.76 |
| expert down | 981.65 | 544.26 | 437.39 |
| expert up | 710.98 | 389.52 | 321.45 |
| open projections | 559.27 | 279.17 | 280.09 |
| norm3072 | 216.75 | 0.00 | 216.75 |
| host | 184.74 | 0.00 | 184.74 |
| latent down | 346.70 | 171.94 | 174.77 |
| attention output | 241.97 | 108.57 | 133.40 |
| ep | 128.13 | 0.00 | 128.13 |
| slim down4 | 113.45 | 0.00 | 113.45 |
| collapse | 110.11 | 0.00 | 110.11 |
| stage2 expert up | 248.74 | 154.73 | 94.00 |
| index projection | 79.24 | 15.51 | 63.73 |
| vocabulary | 387.75 | 330.91 | 56.84 |
| ffn down | 117.43 | 62.04 | 55.39 |
| embedding open | 20.34 | 0.00 | 20.34 |
