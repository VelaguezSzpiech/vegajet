# Nano morning report • 29 December 2026

Fast Q8 is the default for 1–4 chats. The measured choices for two and four are opt-in Fast Turbo and Fast Turbo-Max respectively. The original 5–10 chat launchers stayed on the protected golden release. No draft training patch shipped.

MEASURED median visible tok/s per chat in prose / code / edit order. Greedy 256 visible tokens with the first excluded. Time to a complete answer in seconds is a separate coding and edit test, scale 0 → 0.85, complete pairs only.

| C | Context | Service | Visible tok/s | Complete s | Pairs |
|---:|---|---|---|---|---:|
|1|8K|Fast Q8|187.4 / 237.2 / 281.7|1.87 → 1.33|2|
|1|250K|Fast Q8|182.9 / 225.8 / 287.5|4.67 → 2.84|2|
|1|1M|Fast Q8|180.4 / 217.6 / 283.4|0.51 → 0.50|1|
|2|8K|Fast Turbo|170.4 / 204.4 / 234.8|2.76 → 1.16|2|
|2|250K|Fast Turbo|147.8 / 197.2 / 227.0|5.33 → 3.03|2|
|2|1M|Fast Turbo|149.4 / 188.5 / 214.0|0.77 → 0.76|1|
|4|8K|Fast Max|132.3 / 159.1 / 172.3|2.68 → 1.73|3|
|4|250K|Fast Max|124.6 / 144.2 / 167.4|3.69 → 1.49|2|
|8|8K|Staged Max|96.9 / 109.0 / 115.8|5.56 → 3.84|3|
|8|250K|Staged Max|93.9 / 104.7 / 113.0|5.81 → 4.12|3|
|10|8K|Staged Max|87.9 / 94.8 / 104.7|6.92 → 4.49|3|
|10|250K|Staged Max|84.2 / 90.2 / 97.0|7.00 → 4.74|4|

C4/8/10 cannot host 1M per chat. At 1M both edit baselines capped. Concise finished them in 1.678 and 2.495 s. For all 15 complete Fast pairs, answers took 3.06 → 1.74 s on average. Five pairs had caps. The active adapter exceeded 1% overhead at M4/8/12.

At 10×250K, golden Q8 gave 79.7 / 85.1 / 95.6 and golden Turbo 83.6 / 88.4 / 100.6. Both staged replacements lost on aggregate. Staged Max gave 90.18 harmonic tok/s/chat and matched raw on 53,846 IDs. All staged tiers got 30/30 facts with and without Concise. Experimental aliases only.

Fast Q8 640/640 KL 0 against frozen 16K. Turbo 632/640 KL 0.003078. Max 623/640 KL 0.008914. Original speed and 5% context goals missed. Q8 M4 grew 8.30%. Verify cost and acceptance remain limiting. Track 5 ran for 31.23 s. Ten-chat prose/code changed −0.29% / −1.04%. One active chat in the ten-slot engine differed from raw even in the control. Dropped once.

Installed Q8 recalled 21/21 plus growth 3/3. Fourteen real Pi turns at the 256-token test cap, eight thought-only. Q8 C4 read medians 990 and 105 ms, slowest 2,302 and 385 ms. The uncached growth read included 246 s cooling. No timed decode pause observed. A stale heartbeat stopped Q8 after the delegate checks. The auditor cleared transient HOLD.cleared-1798516230 once. No trip, UE or DE. The Pi SDK then passed 1/2/4 on Turbo and 10 on golden Q8.

Both agy profiles found the canonical skill. 13/13 routes and 1,737/1,737 hashes checked. See [full results](final/FAST_RESULTS.md), [guide](../SWARM.md), [waves](WAVES.md) and [evidence](final/proof/). Local checkpoints 4d173047, 8191a94f, 459d1be0, d824f4f1, ad8dc7ff. No push. No new tuning.

Heretic remains separate. Short staged Max check 10/10, Pi 8 and 10 passed. Supplemental Turbo Pi cache tests pinned the displayed title to match the recorded prefix. Normal clients were checked separately. No speed or refusal claim for Heretic.

Local release 4a4c166c. Independent [audit](final/proof/final-audit.md) passed with zero P0/P1. GPUQ managed and idle, all cards clear, zero swap and no Nano workers or listeners. See [final evidence](DONE). Stop here.
