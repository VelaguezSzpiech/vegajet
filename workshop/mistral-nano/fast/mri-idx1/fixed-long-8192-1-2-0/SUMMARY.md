# Nano fast · idx1 · M 2 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 8.6007 ms, submit through join 8.1258 ms.
DERIVED scaling factor 0.887397 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 674.03 | 0.00 | 674.03 |
| ffn up | 800.54 | 205.75 | 594.79 |
| collapse | 512.77 | 0.00 | 512.77 |
| stage1 routing | 494.88 | 0.00 | 494.88 |
| host | 474.92 | 0.00 | 474.92 |
| attention | 448.77 | 0.00 | 448.77 |
| combined projections | 1156.70 | 709.97 | 446.74 |
| recur lanes large | 415.66 | 0.00 | 415.66 |
| tile2d | 284.39 | 0.00 | 284.39 |
| expert down | 606.55 | 329.95 | 276.60 |
| index | 206.69 | 0.00 | 206.69 |
| norm3072 | 204.03 | 0.00 | 204.03 |
| expert up | 413.81 | 237.39 | 176.42 |
| latent down | 319.50 | 172.42 | 147.07 |
| attention output | 238.35 | 108.57 | 129.79 |
| ep | 129.31 | 0.00 | 129.31 |
| open projections | 405.33 | 279.17 | 126.15 |
| stage2 expert up | 182.59 | 94.00 | 88.59 |
| index projection | 85.79 | 15.51 | 70.28 |
| ffn down | 117.56 | 62.04 | 55.52 |
| vocabulary | 378.53 | 330.91 | 47.61 |
| group | 35.21 | 0.00 | 35.21 |
| embedding open | 14.77 | 0.00 | 14.77 |
