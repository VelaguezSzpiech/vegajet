# G c8cbdc23 — stock RAM-only replay, 2026-12-27

**Token IDs EXACT (72/72). Best-logit hashes NOT EXACT (3/9 pairs match).** Single authorized job `6ab9c38797974041af106a3e0dcac76f`, `card.sh live 420 0`, stock, context 4096, 768 MiB RAM, 8 slots, no disk. `PASS replay 7 fresh comparisons + 2 parallel branches`. All nine replayed answers matched their cold references, 8 emitted IDs each. All expected reuse counts passed. No promotion or installation.

## MEASURED on device

Times in ms. Off = fresh, no cache. Multi A0 is a miss; the next six are session-ram hits. Prompt is the engine-reported prompt time; TTFT is the server-reported first_token_ms, including queuing. Cold requests ran first, then multi; heat and switch waits differ. Not a controlled speed bracket.

| Turn | Input | Rows kept | Off prompt | Multi prompt | Off TTFT | Multi TTFT | Best hash |
|---|---:|---:|---:|---:|---:|---:|---|
| A0 | 1342 | 0 | 3012 | 5711 | 3037.28 | 5722.56 | equal |
| B0 | 1405 | 1024 | 3022 | 2381 | 3032.02 | 2392.80 | equal |
| A1 | 2633 | 1280 | 5870 | 5793 | 5891.44 | 5816.15 | differs |
| B1 | 2696 | 1280 | 5969 | 6380 | 5983.63 | 6399.23 | differs |
| A2 | 3497 | 2560 | 9789 | 4807 | 9808.31 | 4829.54 | differs |
| rewind | 1342 | 1280 | 4769 | 1514 | 4776.58 | 1526.52 | equal |
| edit | 3499 | 2560 | 11467 | 4586 | 11483.13 | 4608.11 | differs |
| **Total** | **16414** | **9984** | **43898** | **31172** | **44012.39** | **31294.91** | **3/7** |

Seven-turn TTFT sum was 28.9% lower. Six matched RAM hits only: 40,975.11 → 25,572.35 ms (37.6% lower); median 5,937.54 → 4,718.83 ms. B1 was slower despite reuse. No decode-speed inference.

Both parallel requests used A2's prompt. Isolated ran first (miss, 0 kept, prompt 12,804 ms, TTFT 12,832.11 ms). Shared branch ran second (RAM, 1,024 kept, prompt 11,008 ms, TTFT 23,890.56 ms including queueing). Excluded from seven-turn totals.

## Device best-logit hashes

Paired counts agree, 21 for A0/B0/rewind and 24 otherwise. All mismatches are at >2048 tokens. The isolated miss differs from cold A2 but matches warm A2, so the divergence cannot be attributed solely to RAM hits. No claim of byte-level exactness.

| Turn | Cold | Replay |
|---|---|---|
| A0 | b23ad7a3b68bc027 | b23ad7a3b68bc027 |
| B0 | c9cbe3cefa96394d | c9cbe3cefa96394d |
| A1 | 91715e82a770d925 | 1c157cc94e6902bd |
| B1 | 902d0c257a644cec | a6236730f1e7d202 |
| A2 | 29617443eefa8db8 | 12c72eeaddf14989 |
| rewind | b23ad7a3b68bc027 | b23ad7a3b68bc027 |
| edit | 9fa26c62e2846ed0 | 93a05d9985c451fa |
| isolated | 29617443eefa8db8 | 12c72eeaddf14989 |
| branch | 29617443eefa8db8 | 6f45a0e592449500 |

## Evidence and release

Original live.sha256 digest `8037122bbd72194257e8cba4668be28b571bc83682c38355a6ca80df58c941a9`, guarded copy `4309a1d573958a5c742845d13b8c890a83ecd0769fce4fa29f11a2c93c9cc1f2`, engine `ae5729bdefeb9be3b9b9f90f1a618d5ebdd401ef75b6d0f04d39dcf67dfd1190`. See `spd/work/G-stock-c8cbdc23.json`, `G-stock-run.log`, `cards/cert-G-c8cbdc23.{log,out}`, `G-replay-compared.json`, `g_result.py`. Device request IDs and returned sequences retained locally, no prompt copies.

Server exited 0 at 17:25:20 UTC. Peak 25,772 MiB/card, 67°C memory, 77°C junction, no new memory errors. Postflight passed first poll, queue empty, `prod/live` inode 2065:2523884 and manifest SHA restored at 17:25:21 UTC. Installed target remains bab54646.
