# Nano fast · controls · M 12 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 19.3466 ms, submit through join 19.1065 ms.
DERIVED scaling factor 0.928255 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 4186.88 | 0.00 | 4186.88 |
| row mix | 1586.57 | 0.00 | 1586.57 |
| recur lanes large | 1525.83 | 0.00 | 1525.83 |
| stage1 routing | 1427.84 | 0.00 | 1427.84 |
| ffn up | 1170.08 | 204.78 | 965.31 |
| combined projections | 1670.12 | 714.81 | 955.30 |
| expert down | 2093.44 | 1215.79 | 877.65 |
| collapse | 569.76 | 0.00 | 569.76 |
| tile2d | 392.35 | 0.00 | 392.35 |
| full chunk | 389.12 | 0.00 | 389.12 |
| expert up | 1174.32 | 868.33 | 305.99 |
| latent down | 455.62 | 171.82 | 283.81 |
| open projections | 528.96 | 279.17 | 249.78 |
| host | 240.09 | 0.00 | 240.09 |
| norm3072 | 203.73 | 0.00 | 203.73 |
| attention output | 267.82 | 108.57 | 159.25 |
| vocabulary | 469.81 | 330.91 | 138.89 |
| ep | 133.97 | 0.00 | 133.97 |
| stage2 expert up | 481.13 | 347.46 | 133.67 |
| ffn down | 139.54 | 62.04 | 77.50 |
| index projection | 88.89 | 15.51 | 73.38 |
| attention | 69.69 | 0.00 | 69.69 |
| embedding open | 43.29 | 0.00 | 43.29 |
| group | 37.72 | 0.00 | 37.72 |
