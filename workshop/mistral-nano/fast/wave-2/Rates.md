# Visible decode and acceptance by workload

MEASURED. Each cell gives prose, code and edits in that order. The first token is excluded. † marks at least one cooling wait during the whole arm, including prefill. Speed includes any wait inside decode. Long C4 measurements use four private 250K copies. The comparisons use separate histories per chat.

| C | Arm | 8K visible tok/s | Long visible tok/s | 8K draft ms per round | Long draft ms per round | 8K tokens per round | Long tokens per round | 8K accepted % | Long accepted % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | raw | 144.4 / 145.5 / 143.8 | 135.1 / 134.8 / 134.7 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | — / — / — | — / — / — |
| 1 | fast | 182.4 / 230.1 / 270.7 | 172.6 / 208.8 / 265.1 | 0.528 / 0.713 / 0.648 | 0.566 / 0.727 / 0.653 | 1.56 / 2.11 / 2.58 | 1.61 / 2.11 / 2.88 | 42.0 / 57.8 / 58.6 | 44.9 / 60.0 / 67.0 |
| 1 | turbo | 174.2 / 238.3 / 269.0 | 172.6 / 200.0 / 260.4 | 0.596 / 0.772 / 0.663 | 0.587 / 0.691 / 0.606 | 1.56 / 2.25 / 2.60 | 1.66 / 2.00 / 2.83 | 33.5 / 57.8 / 57.6 | 43.4 / 57.0 / 64.5 |
| 2 | raw | 124.4 / 122.6 / 124.2 | 114.6 / 113.4 / 114.6 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | — / — / — | — / — / — |
| 2 | fast | 155.7 / 196.0 / 219.9 | 143.7 / 173.5 / 196.6 | 0.706 / 0.939 / 0.841 | 0.715 / 0.908 / 0.876 | 1.58 / 2.13 / 2.46 | 1.59 / 2.10 / 2.64 | 40.0 / 61.4 / 60.6 | 44.2 / 65.0 / 68.0 |
| 2 | turbo | 161.2 / 200.2 / 231.0 | 145.0 / 180.8 / 199.4 | 0.749 / 0.939 / 0.856 | 0.767 / 0.956 / 0.875 | 1.64 / 2.17 / 2.55 | 1.64 / 2.20 / 2.64 | 41.9 / 60.6 / 62.5 | 45.7 / 66.9 / 67.2 |
| 4 | raw | 108.9 / 107.9 / 109.1 | 101.0 / 99.8 / 101.3 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | — / — / — | — / — / — |
| 4 | fast | 125.3 / 146.9 / 166.5 | 114.9 / 136.5 / 145.4 | 0.853 / 1.271 / 1.102 | 0.931 / 1.277 / 1.139 | 1.51 / 2.03 / 2.38 | 1.53 / 2.09 / 2.35 | 44.0 / 66.3 / 67.0 | 46.9 / 69.5 / 68.0 |
| 4 | turbo | 129.9 / 152.7 / 172.4 | 112.1 / 140.3 / 154.4 | 0.786 / 1.254 / 1.084 | 0.962 / 1.281 / 1.117 | 1.51 / 2.06 / 2.39 | 1.47 / 2.12 / 2.48 | 46.1 / 64.3 / 66.2 | 43.2 / 68.2 / 69.0 |

Acceptance divides the number of accepted proposals by all proposals for the arm. It includes the chat’s suffix copies. [Individual timings and slowest chat](MEASURED.md) · [Per-kernel measurements](MRI.md)

Excluded responses 0
Scored turns 210 with 0 arms reporting any cooling delay.
