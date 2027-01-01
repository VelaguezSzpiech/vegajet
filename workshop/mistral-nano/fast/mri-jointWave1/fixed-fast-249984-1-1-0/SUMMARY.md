# Nano fast · jointWave1 · M 1 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 7.1728 ms, submit through join 6.9411 ms.
DERIVED scaling factor 0.889088 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 668.39 | 0.00 | 668.39 |
| index | 648.32 | 0.00 | 648.32 |
| ffn up | 804.84 | 206.84 | 598.00 |
| combined projections | 1191.50 | 714.81 | 476.68 |
| attention | 460.54 | 0.00 | 460.54 |
| quick row | 316.21 | 0.00 | 316.21 |
| expert up | 380.65 | 129.05 | 251.60 |
| expert down | 429.77 | 181.45 | 248.32 |
| host | 231.72 | 0.00 | 231.72 |
| norm3072 | 212.73 | 0.00 | 212.73 |
| ep | 124.33 | 0.00 | 124.33 |
| open projections | 395.75 | 279.17 | 116.58 |
| attention output | 216.78 | 108.57 | 108.22 |
| latent down | 272.03 | 172.67 | 99.36 |
| stage2 expert up | 137.31 | 51.50 | 85.81 |
| solo down | 84.82 | 0.00 | 84.82 |
| index projection | 84.80 | 15.51 | 69.29 |
| ffn down | 100.94 | 62.04 | 38.90 |
| group | 35.34 | 0.00 | 35.34 |
| vocabulary | 364.35 | 330.91 | 33.43 |
| embedding open | 11.74 | 0.00 | 11.74 |
