# Visible decode and acceptance by workload

MEASURED. Each cell gives prose, code and edits in that order. The first token is excluded. † marks at least one cooling wait during the whole arm, including prefill. Speed includes any wait inside decode. Long C4 measurements use four private 250K copies. The comparisons use separate histories per chat.

| C | Arm | 8K visible tok/s | Long visible tok/s | 8K draft ms per round | Long draft ms per round | 8K tokens per round | Long tokens per round | 8K accepted % | Long accepted % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | raw | 131.7 / 131.0 / 131.9 | 123.5 / 123.7 / 123.7 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | — / — / — | — / — / — |
| 1 | copy | 174.0 / 222.7 / 252.0 | 162.2 / 200.8 / 244.9 | 0.522 / 0.704 / 0.677 | 0.570 / 0.727 / 0.654 | 1.58 / 2.16 / 2.62 | 1.62 / 2.16 / 2.88 | 43.2 / 63.1 / 60.0 | 45.0 / 61.0 / 66.7 |
| 1 | fast | 182.2 / 232.4 / 273.8 | 173.7 / 210.5 / 264.7 | 0.531 / 0.690 / 0.638 | 0.520 / 0.689 / 0.657 | 1.56 / 2.09 / 2.58 | 1.59 / 2.11 / 2.87 | 40.6 / 57.8 / 58.4 | 46.9 / 60.1 / 66.5 |
| 2 | raw | 123.1 / 121.7 / 123.3 | 113.2 / 111.9 / 113.5 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | — / — / — | — / — / — |
| 2 | copy | 148.0 / 182.6 / 205.8 | 132.8 / 160.7 / 184.0 | 0.697 / 0.920 / 0.841 | 0.721 / 0.894 / 0.908 | 1.58 / 2.10 / 2.49 | 1.56 / 2.09 / 2.64 | 41.8 / 64.8 / 60.4 | 46.6 / 64.4 / 66.9 |
| 2 | fast | 157.4 / 199.1 / 222.7 | 140.7 / 174.4 / 197.4 | 0.711 / 0.944 / 0.813 | 0.753 / 0.880 / 0.885 | 1.59 / 2.15 / 2.46 | 1.59 / 2.10 / 2.64 | 39.5 / 61.8 / 59.7 | 42.0 / 65.0 / 67.8 |
| 4 | raw | 105.0 / 104.8 / 106.9 | 98.4 / 96.7 / 99.0 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | — / — / — | — / — / — |
| 4 | copy | 118.5 / 143.9 / 161.6 | 111.1 / 132.0 / 141.3 | 0.899 / 1.316 / 1.132 | 0.977 / 1.304 / 1.172 | 1.49 / 2.08 / 2.39 | 1.55 / 2.10 / 2.35 | 44.9 / 65.3 / 66.3 | 46.4 / 68.5 / 68.0 |
| 4 | fast | 126.2 / 148.3 / 165.3 | 115.7 / 136.4 / 146.2 | 0.843 / 1.269 / 1.105 | 0.876 / 1.278 / 1.138 | 1.51 / 2.04 / 2.36 | 1.51 / 2.10 / 2.36 | 44.7 / 66.3 / 66.5 | 46.5 / 69.9 / 68.0 |

Acceptance divides the number of accepted proposals by all proposals for the arm. It includes the chat’s suffix copies. [Individual timings and slowest chat](MEASURED.md) · [Per-kernel measurements](MRI.md)

Excluded responses 0
Scored turns 210 with 0 arms reporting any cooling delay.
