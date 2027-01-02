# Nano fast · idx2b · M 5 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 10.8498 ms, submit through join 10.5726 ms.
DERIVED scaling factor 0.904063 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 1038.59 | 0.00 | 1038.59 |
| stage1 routing | 777.35 | 0.00 | 777.35 |
| recur lanes large | 757.42 | 0.00 | 757.42 |
| ffn up | 908.84 | 204.78 | 704.06 |
| combined projections | 1366.36 | 710.94 | 655.43 |
| collapse | 525.22 | 0.00 | 525.22 |
| attention | 474.89 | 0.00 | 474.89 |
| expert down | 1112.14 | 652.39 | 459.75 |
| tile2d | 341.08 | 0.00 | 341.08 |
| host | 277.22 | 0.00 | 277.22 |
| index | 223.77 | 0.00 | 223.77 |
| expert up | 682.39 | 467.30 | 215.09 |
| norm3072 | 205.73 | 0.00 | 205.73 |
| open projections | 466.71 | 279.17 | 187.54 |
| latent down | 356.20 | 172.42 | 183.78 |
| attention output | 246.30 | 108.57 | 137.74 |
| ep | 126.71 | 0.00 | 126.71 |
| stage2 expert up | 291.90 | 185.62 | 106.29 |
| vocabulary | 402.38 | 330.79 | 71.59 |
| index projection | 85.92 | 15.51 | 70.41 |
| ffn down | 123.35 | 62.04 | 61.31 |
| group | 36.16 | 0.00 | 36.16 |
| embedding open | 23.14 | 0.00 | 23.14 |
