# Nano fast · idx2b · M 20 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 21.2983 ms, submit through join 21.0484 ms.
DERIVED scaling factor 0.933959 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| recur lanes large | 2478.54 | 0.00 | 2478.54 |
| row mix | 2181.84 | 0.00 | 2181.84 |
| stage1 routing | 2177.54 | 0.00 | 2177.54 |
| expert down | 3266.50 | 1622.03 | 1644.48 |
| combined projections | 2202.69 | 714.81 | 1487.87 |
| ffn up | 1552.17 | 205.26 | 1346.90 |
| collapse | 875.01 | 0.00 | 875.01 |
| expert up | 1702.64 | 1148.38 | 554.27 |
| full chunk | 521.60 | 0.00 | 521.60 |
| index | 406.12 | 0.00 | 406.12 |
| tile2d | 363.72 | 0.00 | 363.72 |
| latent down | 459.66 | 170.49 | 289.17 |
| open projections | 541.96 | 279.17 | 262.78 |
| host | 249.94 | 0.00 | 249.94 |
| vocabulary | 558.81 | 330.91 | 227.89 |
| stage2 expert up | 697.82 | 473.65 | 224.17 |
| norm3072 | 214.62 | 0.00 | 214.62 |
| attention output | 280.41 | 108.57 | 171.84 |
| ep | 133.93 | 0.00 | 133.93 |
| ffn down | 158.59 | 62.04 | 96.55 |
| attention | 78.56 | 0.00 | 78.56 |
| index projection | 90.78 | 15.51 | 75.27 |
| embedding open | 68.52 | 0.00 | 68.52 |
| group | 36.39 | 0.00 | 36.39 |
