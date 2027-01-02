# Independent replay comparisons

MEASURED on the completed 43 turns. Compare entire sequences, including reasoning, EOS and any capped prefix. Original raw K0 precedes the three K2 arms.

| Active | Comparison | Entire replies equal | First difference in direct prose and code |
|---:|---|---:|---|
| 1 | raw vs first | 0/5 | prose1[0] at 10, code1[0] at 36 |
| 1 | raw vs test | 0/5 | prose1[0] at 10, code1[0] at 13 |
| 1 | raw vs last | 0/5 | prose1[0] at 10, code1[0] at 36 |
| 1 | first vs test | 0/5 | prose1[0] at 14, code1[0] at 13 |
| 1 | first vs last | 3/5 | code1[0] at 178 |
| 1 | test vs last | 0/5 | prose1[0] at 14, code1[0] at 13 |
| 10 | raw vs first | 50/50 | No differences |
| 10 | raw vs test | 50/50 | No differences |
| 10 | raw vs last | 50/50 | No differences |
| 10 | first vs test | 50/50 | No differences |
| 10 | first vs last | 50/50 | No differences |
| 10 | test vs last | 50/50 | No differences |

The one-chat raw control is invalid for a lossless speed claim, even with no training changes. The single active slot uses the golden ten-slot dispatcher. Scalar and batched dispatches differ. There is no evidence isolating an individual kernel here. The ten-chat comparisons clear live replay but fail the 5% speed gate. This is separate from the Fast tests using canonical single-row dispatch.
