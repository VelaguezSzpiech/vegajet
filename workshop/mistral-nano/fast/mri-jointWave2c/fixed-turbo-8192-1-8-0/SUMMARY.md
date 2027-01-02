# Nano fast · jointWave2c · M 8 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 10.7416 ms, submit through join 10.5890 ms.
DERIVED scaling factor 0.901741 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| row mix i8 | 1043.78 | 0.00 | 1043.78 |
| ffn up | 958.19 | 205.50 | 752.69 |
| combined projections | 1421.06 | 714.81 | 706.25 |
| expert down | 1439.27 | 889.44 | 549.84 |
| recur lanes large | 534.11 | 0.00 | 534.11 |
| collapse | 444.02 | 0.00 | 444.02 |
| stage1 routing | 434.11 | 0.00 | 434.11 |
| tile2d | 376.88 | 0.00 | 376.88 |
| full chunk | 289.10 | 0.00 | 289.10 |
| index | 243.52 | 0.00 | 243.52 |
| expert up | 874.50 | 633.68 | 240.82 |
| norm3072 | 223.15 | 0.00 | 223.15 |
| latent down | 367.20 | 172.79 | 194.41 |
| open projections | 467.34 | 279.17 | 188.17 |
| host | 152.65 | 0.00 | 152.65 |
| attention output | 252.79 | 108.57 | 144.22 |
| ep | 129.15 | 0.00 | 129.15 |
| stage2 expert up | 365.27 | 254.42 | 110.85 |
| vocabulary | 422.86 | 330.91 | 91.94 |
| index projection | 85.03 | 15.51 | 69.52 |
| ffn down | 126.24 | 62.04 | 64.20 |
| attention | 59.38 | 0.00 | 59.38 |
| embedding open | 32.04 | 0.00 | 32.04 |
