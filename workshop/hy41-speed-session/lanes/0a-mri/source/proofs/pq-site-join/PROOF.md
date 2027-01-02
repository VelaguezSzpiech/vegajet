# pq-site-join: hyper connection sites read their partial sums eight at a time
- Now, 128 rows, MEASURED (prefill/work/cards/v7-128-c0.log): site_mix 134 to 149 us, site_out 42 us, site_part 21 us; floor 3 to 4 us each.
- Cause, READ from the object (engine_v7/mod/vj_hy41_prefill_attn.s): the last group adds 48 partial sums for each of 9 values, one read, one wait at a time = 432 round trips in one wave.
- Change: 8 reads, then the same 8 additions in the same order. Bits stay the same. 54 round trips instead of 432.
- Forecast, ESTIMATE: 432 x about 0.25 us = 108 us becomes about 20 us; site_mix 134 -> about 50 us, two per layer.
- Refuted if the simulator (old and new, same version) saves less than 40 us per site_mix at 128 rows, or one bit differs.
- The iron-rule tool has no part for hyper connections ("no layer has this part"), so there is NO exit code 0 for this one. No card run may rest on this file alone.
