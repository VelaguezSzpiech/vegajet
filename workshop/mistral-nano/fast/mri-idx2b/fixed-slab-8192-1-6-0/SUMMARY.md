# Nano fast · idx2b · M 6 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 11.4923 ms, submit through join 11.2691 ms.
DERIVED scaling factor 0.907794 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| exchange mix | 1121.27 | 0.00 | 1121.27 |
| stage1 routing | 870.76 | 0.00 | 870.76 |
| recur lanes large | 867.34 | 0.00 | 867.34 |
| ffn up | 972.79 | 204.78 | 768.02 |
| combined projections | 1411.33 | 710.94 | 700.39 |
| collapse | 537.05 | 0.00 | 537.05 |
| expert down | 1232.28 | 733.67 | 498.60 |
| attention | 480.44 | 0.00 | 480.44 |
| tile2d | 354.69 | 0.00 | 354.69 |
| index | 230.65 | 0.00 | 230.65 |
| expert up | 754.59 | 524.12 | 230.47 |
| host | 223.16 | 0.00 | 223.16 |
| norm3072 | 204.94 | 0.00 | 204.94 |
| open projections | 480.30 | 279.17 | 201.12 |
| latent down | 362.35 | 172.55 | 189.81 |
| attention output | 250.66 | 108.57 | 142.09 |
| ep | 129.27 | 0.00 | 129.27 |
| stage2 expert up | 320.89 | 209.55 | 111.34 |
| vocabulary | 408.43 | 330.91 | 77.52 |
| index projection | 91.58 | 15.51 | 76.07 |
| ffn down | 125.02 | 62.04 | 62.98 |
| group | 36.42 | 0.00 | 36.42 |
| embedding open | 26.07 | 0.00 | 26.07 |
