# Nano fast · baseline · M 24 · 8,192 tokens

MEASURED on three MI50 at 175 W, 1140 MHz HBM. One document, fixed teacher inputs. DERIVED matrix-read floors and attributed times. A stamp separates barrier groups. Concurrent packets share a measurement.

MEASURED whole step 24.0641 ms, submit through join 23.8477 ms.
DERIVED scaling factor 0.942618 distributes the uninstrumented card span over the slowest rank of each layer and group. The page also shows the exporter's additive stamp correction. Use gaps.csv for the ranking.
The floor uses the template ceiling of 862 GB/s. Matrix traffic counts each recognized matrix once, with distinct selected experts per layer. Zero means no identified matrix. KV traffic, interconnect and arithmetic are excluded from this lower bound.

| Part | DERIVED net µs | DERIVED floor µs | DERIVED gap µs |
|---|---:|---:|---:|
| combined projections | 4157.55 | 1166.29 | 2991.26 |
| recur lanes large | 2989.72 | 0.00 | 2989.72 |
| row mix | 2624.17 | 0.00 | 2624.17 |
| stage1 routing | 2593.37 | 0.00 | 2593.37 |
| expert down | 3777.07 | 1790.87 | 1986.20 |
| ffn up | 1410.99 | 142.50 | 1268.49 |
| expert up | 2205.80 | 1272.12 | 933.68 |
| full chunk | 595.51 | 0.00 | 595.51 |
| collapse | 490.54 | 0.00 | 490.54 |
| index | 421.95 | 0.00 | 421.95 |
| open projections | 499.02 | 186.12 | 312.91 |
| vocabulary | 591.96 | 330.91 | 261.05 |
| stage2 expert up | 776.34 | 518.75 | 257.59 |
| norm3072 | 222.16 | 0.00 | 222.16 |
| host | 216.47 | 0.00 | 216.47 |
| ep | 140.94 | 0.00 | 140.94 |
| attention | 90.38 | 0.00 | 90.38 |
| attention output | 145.05 | 62.04 | 83.01 |
| embedding open | 78.54 | 0.00 | 78.54 |
| group | 36.61 | 0.00 | 36.61 |
