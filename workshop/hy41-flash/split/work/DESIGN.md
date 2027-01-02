# SPLIT: no matrix is read completely by every card (coordinator, 2026-12-25 03:25)
Owner's order: 250 tok/s raw must be possible with the layout. Today five matrices are read whole on each card; reading alone is 4288 us per token = 233 tok/s.

| matrix | MB per layer and card today | after | exchanged result | hidden behind |
|---|---|---|---|---|
| q_a, kv_a | 5.22 | 1.74 | 1024 + 576 values by rows, 2.1 KB to each peer | gate matrix share, 20 us in window layers, about half in sparse ones |
| router, routed_down | 8.16 | 2.72 | 1536 values by rows + the best 16 (score, id) of each card's 170 or 171 experts | shared gate/up share, 3.8 us |
| routed_up | 5.01 | 1.67 | third of the summed expert output (reduce-scatter, 2 KB to each peer), then 1/3 of the columns | shared down share, 1.9 us |

DERIVED (sizes from the file header, 881 GB/s): 166 + 253 + 156 = 575 us less reading per token; floor 4288 -> 3713 us = 269 tok/s. PCIe itself 0.2 to 0.3 us per exchange, plus latency, which must be MEASURED (assume 2 to 4 us).
250 tok/s = 4000 us then still needs about four launches per layer at nearly full reading rate (4 launches 3982, 6 launches 4117, 8 launches 4251, 13 launches 4587 us). The split makes 250 possible; it does not deliver it alone.

## How
1. No launch of its own for an exchange. The tiles of the small split matrix come first in their launch and push their rows to both peers as cells (put_cell, vj_hy41_cells.hiph); the remaining groups of the same launch read the large independent matrix meanwhile. The NEXT launch takes the cells at its start (take_cells, 200 ms limit, status). Receivers are few groups; nobody else waits.
2. q_a and kv_a: norms (q_a_norm, kv_a_norm) need all values, so they are computed after collecting, once per card.
3. Choice of experts: each card takes the best 16 of its third with the same tie rule, the union of 48 holds the best 16 of all 512 exactly. This also shortens the serial choice at the end of ffn_in (5 to 7 us).
4. routed_up: order of summation changes (experts summed first, then multiplied). Same number formats. Rounding only; limit 1e-6 relL2 against double as everywhere.
5. Rows of q_a, kv_a, router and routed_down are computed exactly as today, so the collected vectors must be BIT-IDENTICAL to today's. That is the test.
6. New inbox slots with their own tags in the peer inbox; two halves alternating, as in the site exchange. The x8 card is the slow one, plan for it.
7. Memory: keep the full matrices during A/B; afterwards each card keeps its third, freeing about 0.5 GB per card.

## Order of work and exit conditions
A. q_a + kv_a (completely hidden behind the gate): expected 166 us or a bit less. The mechanism is proven here.
B. router + routed_down + parallel choice: expected 253 us plus part of the choice, minus unhidden latency.
C. routed_up: 156 us minus latency; build only if the latency measured in A leaves at least 60 us per token.
Drop a part if its whole-step gain is under half of its forecast, and say why.
