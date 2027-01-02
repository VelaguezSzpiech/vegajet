# Visible decode and acceptance by workload

MEASURED. Each cell gives prose, code and edits in that order. The first token is excluded. † marks at least one cooling wait during the whole arm, including prefill. Speed includes any wait inside decode. Long C4 measurements use four private 250K copies. The comparisons use separate histories per chat.

| C | Arm | 8K visible tok/s | Long visible tok/s | 8K draft ms per round | Long draft ms per round | 8K tokens per round | Long tokens per round | 8K accepted % | Long accepted % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | raw | 150.0 / 150.1 / 149.1 | 138.9 / 138.6 / 138.9 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | — / — / — | — / — / — |
| 1 | fast | 181.8 / 233.7 / 272.4 | 174.7 / 212.1 / 266.6 | 0.532 / 0.744 / 0.656 | 0.568 / 0.699 / 0.670 | 1.56 / 2.14 / 2.58 | 1.62 / 2.11 / 2.90 | 40.2 / 58.2 / 58.4 | 44.7 / 60.1 / 67.2 |
| 1 | pathb | 187.4 / 237.2 / 281.7 | 180.4 / 217.6 / 283.4 | 0.490 / 0.658 / 0.642 | 0.556 / 0.694 / 0.681 | 1.54 / 2.06 / 2.60 | 1.63 / 2.10 / 2.93 | 42.7 / 59.0 / 58.7 | 45.6 / 59.3 / 63.6 |
| 2 | raw | 130.3 / 129.9 / 131.5 | 120.8 / 117.7 / 120.8 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | — / — / — | — / — / — |
| 2 | fast | 157.6 / 197.2 / 221.9 | 144.3 / 171.4 / 196.0 | 0.712 / 0.976 / 0.840 | 0.722 / 0.908 / 0.888 | 1.59 / 2.15 / 2.46 | 1.60 / 2.08 / 2.62 | 39.4 / 61.8 / 60.1 | 43.3 / 65.0 / 67.8 |
| 2 | pathb | 162.4 / 198.9 / 226.7 | 149.7 / 180.1 / 214.3 | 0.687 / 0.977 / 0.799 | 0.709 / 1.045 / 0.889 | 1.59 / 2.13 / 2.44 | 1.62 / 2.17 / 2.70 | 40.9 / 57.9 / 60.0 | 43.3 / 63.2 / 67.6 |
| 4 | raw | 112.6 / 111.6 / 113.7 | 104.4 / 102.6 / 105.0 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | — / — / — | — / — / — |
| 4 | fast | 124.9 / 148.0 / 166.9 | 114.8 / 138.0 / 145.9 | 0.841 / 1.238 / 1.090 | 0.901 / 1.286 / 1.135 | 1.50 / 2.04 / 2.38 | 1.51 / 2.12 / 2.34 | 43.7 / 65.8 / 66.9 | 46.9 / 70.7 / 67.9 |
| 4 | pathb | 128.4 / 149.8 / 165.1 | 117.1 / 140.3 / 151.5 | 0.811 / 1.206 / 1.080 | 0.877 / 1.292 / 1.151 | 1.50 / 2.01 / 2.32 | 1.49 / 2.12 / 2.36 | 44.6 / 66.2 / 67.3 | 47.8 / 70.4 / 68.8 |

Acceptance divides the number of accepted proposals by all proposals for the arm. It includes the chat’s suffix copies. [Individual timings and slowest chat](MEASURED.md) · [Per-kernel measurements](MRI.md)

Excluded responses 0
Scored turns 210 with 0 arms reporting any cooling delay.
