# core-real-host: launch-list cache + table-row prefetch

Baseline MEASURED on the real model, arm ffn+dense, three cards (core/work/cards/first5.log):
recording 1024 us, table rows 902 us per step (card step 14375 us, 69.6 tok/s). Plain first4 (router-bf16):
31.094 ms card, 737 us recording, 976 us rows. The host work is serial before submit and after wait_idle.

Change:
- core/hy41_launch_cache.hpp builds a per-card launch template once and per step patches only position fields
  (query_norm, index_store, attend, index scan score grid/n, pick n/own), exchange tags with the parity half of the
  cell boxes, and fused site tags. tests/test_hy41_launch_cache.cpp compares 1,403,600 launches over 800 short
  (tag wrap) and 120 scan positions for plain and ffn+dense against fresh StepBuilder/fused_arm lists: 0 differ.
- RowReader prefetch starts the next known token's rows before wait_idle (prompt positions) or before dump downloads,
  so table reads overlap card execution. Inputs are decoded identically; dump must be byte-equal to first5.

Forecast DERIVED: recording ~100 us, rows ~70 us, saving about 1.75 ms of 1.93 ms host time (claim 1512 us).
Refuted if the new engine dump differs from first5 on the real model or the host medians do not drop by 1000 us.
