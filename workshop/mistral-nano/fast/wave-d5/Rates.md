# Visible decode and acceptance by workload

MEASURED. Each cell gives prose, code and edits in that order. The first token is excluded. † marks at least one cooling wait during the whole arm, including prefill. Speed includes any wait inside decode. C4 at 1M uses a shared document and four private 1,024-position tails. The comparisons use separate histories per chat.

| C | Arm | 8K visible tok/s | 1M visible tok/s | 8K draft ms per round | 1M draft ms per round | 8K tokens per round | 1M tokens per round | 8K accepted % | 1M accepted % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | raw | 132.2 / 132.3 / 132.0 | 123.9 / 123.6 / 123.6 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | — / — / — | — / — / — |
| 1 | copy | 174.5 / 222.6 / 251.9 | 165.4 / 199.6 / 238.9 | 0.508 / 0.687 / 0.671 | 0.565 / 0.736 / 0.666 | 1.59 / 2.17 / 2.62 | 1.65 / 2.15 / 2.88 | 43.5 / 63.2 / 59.4 | 46.6 / 59.9 / 66.2 |
| 1 | merge | 177.4 / 226.6 / 257.3 | 165.9 / 204.0 / 247.7 | 0.488 / 0.699 / 0.645 | 0.562 / 0.730 / 0.669 | 1.58 / 2.18 / 2.60 | 1.62 / 2.15 / 2.90 | 43.8 / 62.4 / 60.3 | 45.0 / 60.4 / 67.1 |
| 1 | burst | 177.3 / 225.9 / 246.6 | 167.3 / 203.9 / 249.6 | 0.486 / 0.692 / 0.654 | 0.548 / 0.729 / 0.671 | 1.58 / 2.16 / 2.62 | 1.62 / 2.15 / 2.95 | 43.8 / 63.0 / 55.8 | 45.7 / 60.5 / 65.9 |
| 2 | raw | 122.9 / 122.1 / 123.2 | 111.9 / 110.9 / 112.1 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | — / — / — | — / — / — |
| 2 | copy | 148.9 / 184.9 / 207.0 | 134.0 / 156.3 / 175.7 | 0.718 / 0.950 / 0.887 | 0.741 / 0.908 / 0.917 | 1.61 / 2.13 / 2.49 | 1.60 / 2.09 / 2.64 | 39.8 / 62.8 / 60.8 | 45.3 / 63.4 / 67.2 |
| 2 | merge | pending | pending | pending | pending | pending | pending | pending | pending |
| 2 | burst | 152.8 / 188.0 / 209.2 | 134.4 / 162.3 / 180.6 | 0.698 / 0.952 / 0.863 | 0.725 / 0.889 / 0.893 | 1.61 / 2.13 / 2.47 | 1.60 / 2.11 / 2.64 | 40.7 / 61.9 / 61.3 | 45.7 / 65.0 / 66.9 |
| 4 | raw | 105.5 / 104.1 / 106.7 | 96.2 / 95.7 / 97.6 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | — / — / — | — / — / — |
| 4 | copy | 119.5 / 143.5 / 159.2 | 99.7 / 115.8 / 130.4 | 0.870 / 1.261 / 1.128 | 0.930 / 1.276 / 1.090 | 1.49 / 2.04 / 2.36 | 1.52 / 2.08 / 2.52 | 44.4 / 66.2 / 66.5 | 49.5 / 67.5 / 71.2 |
| 4 | merge | pending | pending | pending | pending | pending | pending | pending | pending |
| 4 | burst | 119.5 / 144.8 / 162.2 | 103.6 / 116.3 / 128.3 | 0.875 / 1.249 / 1.128 | 0.897 / 1.257 / 1.051 | 1.48 / 2.05 / 2.39 | 1.52 / 2.06 / 2.48 | 45.8 / 66.7 / 66.5 | 51.3 / 66.9 / 70.6 |

Acceptance divides the number of accepted proposals by all proposals for the arm. It includes the chat’s suffix copies. [Individual timings and slowest chat](MEASURED.md) · [Per-kernel measurements](MRI.md)

Excluded responses 0
Scored turns 222 with 0 arms reporting any cooling delay.
