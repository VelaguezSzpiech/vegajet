# Nano fast · jointPathB · M 4 · 249,984 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 9.4178 ms, submit through join 9.2326 ms.
DERIVED scaling factor 0.900523 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 899.26 | 0.00 | 899.26 |
| index | 820.39 | 0.00 | 820.39 |
| ffn up | 808.31 | 205.87 | 602.44 |
| combined projections | 1244.96 | 714.81 | 530.14 |
| attention | 470.10 | 0.00 | 470.10 |
| stage1 routing | 396.96 | 0.00 | 396.96 |
| expert up | 781.53 | 389.52 | 392.01 |
| expert down | 932.64 | 544.26 | 388.38 |
| recur lanes large | 357.88 | 0.00 | 357.88 |
| norm3072 | 219.50 | 0.00 | 219.50 |
| host | 185.14 | 0.00 | 185.14 |
| latent down | 345.57 | 171.45 | 174.12 |
| collapse | 164.89 | 0.00 | 164.89 |
| fold down | 154.18 | 0.00 | 154.18 |
| attention output | 247.37 | 108.57 | 138.80 |
| collapse ep | 119.48 | 0.00 | 119.48 |
| open projections | 391.54 | 279.17 | 112.36 |
| stage2 expert up | 250.55 | 154.73 | 95.81 |
| index projection | 88.88 | 15.51 | 73.37 |
| vocabulary | 386.48 | 330.91 | 55.57 |
| ffn down | 116.65 | 62.04 | 54.61 |
| embedding open | 20.46 | 0.00 | 20.46 |
| ep | 15.04 | 0.00 | 15.04 |
