# Nano fast · idx1 · M 20 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 21.3382 ms, submit through join 21.0306 ms.
DERIVED scaling factor 0.928746 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| recur lanes large | 2465.41 | 0.00 | 2465.41 |
| stage1 routing | 2167.95 | 0.00 | 2167.95 |
| row mix | 2160.34 | 0.00 | 2160.34 |
| expert down | 3243.70 | 1622.03 | 1621.68 |
| combined projections | 2192.96 | 714.81 | 1478.14 |
| ffn up | 1596.66 | 205.38 | 1391.28 |
| collapse | 945.61 | 0.00 | 945.61 |
| expert up | 1680.07 | 1148.38 | 531.69 |
| full chunk | 517.76 | 0.00 | 517.76 |
| index | 422.02 | 0.00 | 422.02 |
| tile2d | 360.09 | 0.00 | 360.09 |
| host | 307.56 | 0.00 | 307.56 |
| latent down | 455.61 | 171.58 | 284.03 |
| open projections | 540.46 | 279.17 | 261.28 |
| stage2 expert up | 692.32 | 473.65 | 218.68 |
| vocabulary | 547.55 | 330.91 | 216.64 |
| norm3072 | 214.21 | 0.00 | 214.21 |
| attention output | 270.90 | 108.57 | 162.33 |
| ep | 130.10 | 0.00 | 130.10 |
| ffn down | 154.54 | 62.04 | 92.50 |
| index projection | 93.06 | 15.51 | 77.55 |
| attention | 76.90 | 0.00 | 76.90 |
| embedding open | 65.94 | 0.00 | 65.94 |
| group | 36.44 | 0.00 | 36.44 |
