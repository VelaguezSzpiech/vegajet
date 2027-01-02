# Nano fast · controls · M 1 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 8.9203 ms, submit through join 8.7082 ms.
DERIVED scaling factor 0.918725 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 2899.02 | 0.00 | 2899.02 |
| exchange mix | 882.56 | 0.00 | 882.56 |
| attention | 601.95 | 52.10 | 549.85 |
| stage1 routing | 373.48 | 0.00 | 373.48 |
| tile2d | 291.02 | 0.00 | 291.02 |
| expert up | 424.19 | 181.91 | 242.29 |
| layernorm | 228.98 | 0.00 | 228.98 |
| host | 212.10 | 0.00 | 212.10 |
| ffn up | 405.97 | 207.81 | 198.16 |
| latent down | 346.84 | 172.55 | 174.29 |
| expert down | 261.58 | 130.11 | 131.47 |
| attention output | 226.74 | 107.60 | 119.14 |
| combined projections | 831.23 | 714.81 | 116.41 |
| open projections | 338.09 | 279.17 | 58.92 |
| index projection | 68.79 | 15.51 | 53.28 |
| vocabulary | 383.07 | 330.91 | 52.16 |
| collapse | 41.23 | 0.00 | 41.23 |
| ffn down | 93.16 | 62.04 | 31.12 |
| embedding open | 10.29 | 0.00 | 10.29 |
