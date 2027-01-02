# Nano fast · joint2 · M 12 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 19.0120 ms, submit through join 18.7419 ms.
DERIVED scaling factor 0.915953 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 3542.29 | 0.00 | 3542.29 |
| row mix | 1547.67 | 0.00 | 1547.67 |
| recur lanes large | 1547.50 | 0.00 | 1547.50 |
| stage1 routing | 1406.60 | 0.00 | 1406.60 |
| ffn up | 1606.91 | 204.53 | 1402.38 |
| combined projections | 1846.89 | 714.81 | 1132.08 |
| expert down | 1963.47 | 1096.00 | 867.47 |
| open projections | 675.30 | 279.17 | 396.13 |
| full chunk | 384.66 | 0.00 | 384.66 |
| tile2d | 383.32 | 0.00 | 383.32 |
| collapse | 378.72 | 0.00 | 378.72 |
| expert up | 1085.00 | 787.62 | 297.38 |
| host | 270.03 | 0.00 | 270.03 |
| latent down | 434.14 | 172.91 | 261.23 |
| norm3072 | 211.11 | 0.00 | 211.11 |
| attention output | 262.11 | 108.57 | 153.54 |
| index projection | 152.32 | 15.51 | 136.81 |
| stage2 expert up | 441.39 | 308.38 | 133.01 |
| vocabulary | 463.61 | 330.91 | 132.69 |
| ep | 131.14 | 0.00 | 131.14 |
| ffn down | 130.61 | 62.04 | 68.58 |
| attention | 67.32 | 0.00 | 67.32 |
| embedding open | 42.84 | 0.00 | 42.84 |
| group | 37.02 | 0.00 | 37.02 |
