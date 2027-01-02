## Installed checks

MEASURED on the local loopback services after the shared client upgrade. Each Pi turn generated exactly 256 tokens using a test budget hook. Pi reported the length cap on stderr. A fully hidden answer contributes zero visible output. Prefill is the server’s read time for the uncached suffix and any state restore. Pi wall time includes local startup. The Q8 system header came directly from Pi. On Turbo and Max the test hook changed only the displayed model name in the system header to match the recorded Q8 prefix. The real provider, requested profile, model ID, questions and session history stayed in place. Separate short client checks use normal headers.

| Service | Chats | Prefix | Turn | Cached minimum | Visible / generated | Read median / slowest ms | Wall s |
|---|---:|---|---:|---:|---:|---:|---:|
| fast | 1 | 1M | 1 | 1,047,552 | 256 / 256 | 75.5 / 75.5 | 2.86 |
| fast | 1 | 1M | 2 | 1,047,584 | 256 / 256 | 417.8 / 417.8 | 2.70 |
| fast | 2 | 1M | 1 | 1,047,552 | 512 / 512 | 77.8 / 79.2 | 2.79 |
| fast | 2 | 1M | 2 | 1,047,584 | 256 / 512 | 419.6 / 421.2 | 3.39 |
| fast | 4 | 250K | 1 | 249,984 | 256 / 1,024 | 990.0 / 2301.7 | 8.06 |
| fast | 4 | 250K | 2 | 250,016 | 0 / 1,024 | 105.2 / 385.2 | 3.40 |
| fast-turbo-concise | 2 | 1M | 1 | 1,047,552 | 512 / 512 | 77.3 / 79.6 | 2.89 |
| fast-turbo-concise | 2 | 1M | 2 | 1,047,584 | 256 / 512 | 423.4 / 424.8 | 3.40 |
| fast-turbo-max-concise | 4 | 250K | 1 | 249,984 | 256 / 1,024 | 69.7 / 70.6 | 3.01 |
| fast-turbo-max-concise | 4 | 250K | 2 | 250,016 | 0 / 1,024 | 105.0 / 385.0 | 3.28 |

All three facts were recovered in each tested copy. The two 1M copies and four 250K copies use private questions on a shared document.
- The 180 ms read goal for fast at 250K on turn 1 was missed at 990.0 ms median and 2301.7 ms slowest.
- The 180 ms read goal for fast at 250K on turn 2 was met at 105.2 ms median and 385.2 ms slowest.
- The 180 ms read goal for fast-turbo-max-concise at 250K on turn 1 was met at 69.7 ms median and 70.6 ms slowest.
- The 180 ms read goal for fast-turbo-max-concise at 250K on turn 2 was met at 105.0 ms median and 385.0 ms slowest.

Growth from 249,984 cached tokens to 524,160, with 128 reserved, recalled 3/3 in 547.82 seconds including prefill. The engine request took 546.36 seconds including 300.24 seconds of active prefill. There were 5 long complete 8,192-token intervals during the read. The final partial interval through the answer took 54.3 seconds. DERIVED extra time of about 246.1 seconds beyond active prefill and decode includes cooling and host overhead. The shutdown log reports 246.011 seconds of cooling over the entire lease. Only the growth interval reached the sampled thresholds. This long growth read is separate from the timed Pi decode cohorts.

### Hardware per lease

MEASURED peaks across cards, taking the maximum of the guard log and the independent timeseries. Each grant included 175 W and 1,140 MHz. No timed decode pause was observed. Long growth prefill cooling is included in the figures above.

| Service | GiB/card | Junction °C | HBM °C | VrMem1 | Requests | UE / DE | Release ms |
|---|---:|---:|---:|---:|---:|---|---:|
| golden-q8 | 28.351 | 73 | 64 | 118 | 132 | 0 / 0 | 124 |
| fast | 26.514 | 83 | 71 | 122 | 42 | 0 / 0 | 122 |
| fast-turbo header check, stopped | 26.566 | 73 | 61 | 115 | 2 | 0 / 0 | 129 |
| fast-turbo | 26.566 | 64 | 56 | 112 | 51 | 0 / 0 | 117 |
| fast-turbo-max | 26.566 | 64 | 56 | 111 | 34 | 0 / 0 | 120 |
| swarm-turbo-max | 28.414 | 62 | 52 | 110 | 35 | 0 / 0 | 127 |
