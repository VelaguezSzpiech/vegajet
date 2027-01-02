# Nano fast · joint2 · M 12 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 15.5145 ms, submit through join 15.3231 ms.
DERIVED scaling factor 0.903082 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| row mix | 1549.32 | 0.00 | 1549.32 |
| recur lanes large | 1525.88 | 0.00 | 1525.88 |
| stage1 routing | 1387.87 | 0.00 | 1387.87 |
| ffn up | 1591.58 | 204.53 | 1387.05 |
| combined projections | 1827.50 | 714.81 | 1112.69 |
| expert down | 1969.47 | 1133.83 | 835.63 |
| open projections | 663.55 | 279.17 | 384.37 |
| tile2d | 380.10 | 0.00 | 380.10 |
| collapse | 373.11 | 0.00 | 373.11 |
| full chunk | 360.15 | 0.00 | 360.15 |
| expert up | 1081.15 | 807.54 | 273.61 |
| index | 268.89 | 0.00 | 268.89 |
| latent down | 421.69 | 172.79 | 248.90 |
| norm3072 | 208.34 | 0.00 | 208.34 |
| host | 191.40 | 0.00 | 191.40 |
| attention output | 262.98 | 108.57 | 154.41 |
| index projection | 149.86 | 15.51 | 134.35 |
| ep | 129.94 | 0.00 | 129.94 |
| vocabulary | 456.68 | 330.91 | 125.77 |
| stage2 expert up | 446.75 | 326.29 | 120.45 |
| ffn down | 129.59 | 62.04 | 67.55 |
| attention | 59.57 | 0.00 | 59.57 |
| embedding open | 42.38 | 0.00 | 42.38 |
| group | 36.75 | 0.00 | 36.75 |
