# Nano fast · idx1 · M 2 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 8.5683 ms, submit through join 8.3128 ms.
DERIVED scaling factor 0.887167 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 703.06 | 0.00 | 703.06 |
| ffn up | 800.40 | 205.87 | 594.54 |
| collapse | 512.82 | 0.00 | 512.82 |
| stage1 routing | 498.62 | 0.00 | 498.62 |
| attention | 453.06 | 0.00 | 453.06 |
| combined projections | 1159.74 | 709.97 | 449.77 |
| recur lanes large | 416.08 | 0.00 | 416.08 |
| index | 365.16 | 0.00 | 365.16 |
| tile2d | 286.24 | 0.00 | 286.24 |
| expert down | 583.01 | 323.73 | 259.28 |
| host | 255.52 | 0.00 | 255.52 |
| norm3072 | 202.81 | 0.00 | 202.81 |
| expert up | 416.47 | 233.97 | 182.50 |
| latent down | 332.33 | 172.06 | 160.27 |
| attention output | 239.32 | 108.57 | 130.75 |
| ep | 128.18 | 0.00 | 128.18 |
| open projections | 406.36 | 279.17 | 127.18 |
| stage2 expert up | 180.56 | 90.55 | 90.01 |
| index projection | 85.84 | 15.51 | 70.33 |
| ffn down | 117.78 | 62.04 | 55.74 |
| vocabulary | 374.67 | 330.91 | 43.75 |
| group | 35.70 | 0.00 | 35.70 |
| embedding open | 14.62 | 0.00 | 14.62 |
