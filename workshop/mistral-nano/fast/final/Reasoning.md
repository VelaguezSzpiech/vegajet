## Answer completion and visible throughput with reasoning

MEASURED. Fast uses only matched completed pairs for the mean number of thought tokens and visible tokens per second. Its code and edit tasks have a 1,536-token limit at 8K and 250K and 820 at 1M. The experimental ten-slot table uses every submitted answer through the cap or completion for those two statistics. Its limit is 732 tokens. The complete-pair timing comparison above uses only prompts that finished on both sides in both tests.

| Service | Prefix | C | Completed off → on | Submitted per setting | Pairs | Mean hidden tokens off → on | Visible tok/s off → on |
|---|---|---:|---|---:|---:|---:|---:|
| Fast Q8 | 8K | 1 | 2 → 2 | 2 | 2 | 386.5 → 220.5 | 64.7 → 95.1 |
| Fast Turbo | 8K | 2 | 2 → 2 | 2 | 2 | 538.0 → 135.0 | 44.4 → 98.4 |
| Fast Max | 8K | 4 | 3 → 4 | 4 | 3 | 355.0 → 175.7 | 45.0 → 64.2 |
| Fast Q8 | 250K | 1 | 2 → 2 | 2 | 2 | 1120.5 → 666.5 | 31.5 → 56.1 |
| Fast Turbo | 250K | 2 | 2 → 2 | 2 | 2 | 1018.5 → 595.5 | 25.5 → 43.5 |
| Fast Max | 250K | 4 | 3 → 3 | 4 | 2 | 520.5 → 101.5 | 62.0 → 78.7 |
| Fast Q8 | 1M | 1 | 1 → 2 | 2 | 1 | 0.0 → 0.0 | 280.4 → 281.9 |
| Fast Turbo | 1M | 2 | 1 → 2 | 2 | 1 | 0.0 → 0.0 | 183.7 → 186.3 |
| Staged Q8 | 250K | 8 | 0 → 5 | 8 | 0 | 731.0 → 483.6 | 0.0 → 16.0 |
| Staged Q8 | 250K | 10 | 0 → 6 | 10 | 0 | 731.0 → 492.8 | 0.0 → 12.9 |
| Staged Q8 | 8K | 8 | 4 → 7 | 8 | 4 | 558.5 → 372.6 | 12.4 → 28.6 |
| Staged Q8 | 8K | 10 | 4 → 9 | 10 | 4 | 593.0 → 319.8 | 8.4 → 28.0 |
| Staged Turbo | 250K | 8 | 0 → 4 | 8 | 0 | 714.6 → 471.9 | 2.3 → 19.9 |
| Staged Turbo | 250K | 10 | 1 → 5 | 10 | 1 | 701.7 → 495.4 | 3.2 → 15.4 |
| Staged Turbo | 8K | 8 | 3 → 7 | 8 | 3 | 603.2 → 337.2 | 10.2 → 29.2 |
| Staged Turbo | 8K | 10 | 4 → 9 | 10 | 4 | 605.5 → 310.9 | 8.3 → 27.6 |
| Staged Max | 250K | 8 | 3 → 6 | 8 | 3 | 631.6 → 425.9 | 8.8 → 24.4 |
| Staged Max | 250K | 10 | 4 → 8 | 10 | 4 | 629.2 → 414.9 | 7.8 → 21.5 |
| Staged Max | 8K | 8 | 3 → 7 | 8 | 3 | 644.4 → 320.8 | 9.2 → 32.3 |
| Staged Max | 8K | 10 | 3 → 9 | 10 | 3 | 657.1 → 340.2 | 6.4 → 27.3 |
