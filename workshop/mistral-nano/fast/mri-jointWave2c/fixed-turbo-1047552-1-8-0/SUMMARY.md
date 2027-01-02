# Nano fast · jointWave2c · M 8 · 1,047,552 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 13.0667 ms, submit through join 12.9089 ms.
DERIVED scaling factor 0.908655 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| index | 2509.61 | 0.00 | 2509.61 |
| row mix i8 | 1058.68 | 0.00 | 1058.68 |
| ffn up | 963.08 | 205.75 | 757.33 |
| combined projections | 1434.08 | 714.81 | 719.26 |
| expert down | 1430.15 | 861.98 | 568.17 |
| recur lanes large | 537.25 | 0.00 | 537.25 |
| collapse | 445.30 | 0.00 | 445.30 |
| stage1 routing | 437.03 | 0.00 | 437.03 |
| tile2d | 377.47 | 0.00 | 377.47 |
| full chunk | 300.79 | 0.00 | 300.79 |
| expert up | 873.50 | 617.09 | 256.40 |
| norm3072 | 223.90 | 0.00 | 223.90 |
| latent down | 375.93 | 172.91 | 203.02 |
| open projections | 468.72 | 279.17 | 189.55 |
| host | 157.84 | 0.00 | 157.84 |
| attention output | 251.24 | 108.57 | 142.67 |
| ep | 130.62 | 0.00 | 130.62 |
| stage2 expert up | 363.96 | 244.88 | 119.08 |
| vocabulary | 422.92 | 330.91 | 92.01 |
| index projection | 85.27 | 15.51 | 69.76 |
| ffn down | 126.53 | 62.04 | 64.49 |
| attention | 60.13 | 0.00 | 60.13 |
| embedding open | 32.76 | 0.00 | 32.76 |
