# Nano fast · jointPathB · M 1 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 7.3305 ms, submit through join 7.0984 ms.
DERIVED scaling factor 0.897769 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 750.26 | 0.00 | 750.26 |
| exchange mix | 653.56 | 0.00 | 653.56 |
| ffn up | 800.43 | 206.96 | 593.47 |
| combined projections | 1207.25 | 713.84 | 493.40 |
| attention | 471.50 | 0.00 | 471.50 |
| quick row | 322.81 | 0.00 | 322.81 |
| expert up | 386.56 | 129.05 | 257.51 |
| expert down | 430.39 | 181.45 | 248.94 |
| host | 232.10 | 0.00 | 232.10 |
| norm3072 | 211.18 | 0.00 | 211.18 |
| open projections | 407.07 | 279.17 | 127.90 |
| ep | 123.87 | 0.00 | 123.87 |
| latent down | 288.38 | 172.42 | 115.95 |
| attention output | 220.61 | 108.57 | 112.04 |
| stage2 expert up | 139.02 | 51.35 | 87.68 |
| solo down | 84.58 | 0.00 | 84.58 |
| index projection | 85.61 | 15.51 | 70.10 |
| ffn down | 102.18 | 62.04 | 40.14 |
| group | 35.55 | 0.00 | 35.55 |
| vocabulary | 365.64 | 330.79 | 34.85 |
| embedding open | 11.92 | 0.00 | 11.92 |
