# Nano fast · idx2b · M 3 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 9.3686 ms, submit through join 9.1128 ms.
DERIVED scaling factor 0.883024 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 831.91 | 0.00 | 831.91 |
| ffn up | 909.94 | 205.99 | 703.95 |
| stage1 routing | 589.15 | 0.00 | 589.15 |
| combined projections | 1240.93 | 713.84 | 527.09 |
| collapse | 526.39 | 0.00 | 526.39 |
| recur lanes large | 524.48 | 0.00 | 524.48 |
| attention | 441.12 | 0.00 | 441.12 |
| expert down | 842.55 | 435.57 | 406.98 |
| tile2d | 315.10 | 0.00 | 315.10 |
| host | 255.80 | 0.00 | 255.80 |
| index | 209.74 | 0.00 | 209.74 |
| norm3072 | 202.92 | 0.00 | 202.92 |
| expert up | 495.69 | 312.23 | 183.46 |
| latent down | 328.24 | 171.33 | 156.90 |
| open projections | 418.87 | 279.17 | 139.70 |
| attention output | 243.89 | 108.57 | 135.32 |
| ep | 126.48 | 0.00 | 126.48 |
| stage2 expert up | 218.67 | 123.91 | 94.77 |
| index projection | 88.34 | 15.51 | 72.83 |
| ffn down | 120.52 | 62.04 | 58.48 |
| vocabulary | 384.22 | 330.91 | 53.31 |
| group | 36.59 | 0.00 | 36.59 |
| embedding open | 17.02 | 0.00 | 17.02 |
