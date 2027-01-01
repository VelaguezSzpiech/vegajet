# Session B, 27 December 2026

Recommended: only `e82c1e99` (B-01-query.patch; proof commits a4b99d40 and 88014de5), candidate-only environment `VJ_HY41_FAR_QUERY=1` in the Python child, not outer launcher. No layout or fence changes. Query outputs independent of scan: each of 16 heads per row owns one 1024-thread group, wave zero reproduces `dense` XOR order, other 15 project Q8 rows, LDS then rotary and exact int8 packing. The threshold `kPT` and both histograms are initialized even with reused scratch. Sparse selection and attention unchanged. Raw near still uses `lin_qk_t`/`split_last_t`, NOT the far branch.

## 8K device evidence from D (Q-A1/Q-B1/Q-A2)

Q8 context 32768, 7702-token case, 1546 generated IDs + 3 best-value hashes exact and 6/6 in all. Median us per pass A/B/A from `spd/work/cards/Q-*.log` (first drafted answer unless marked raw):

| width | A1 | B | A2 | mean A minus B |
|---|---:|---:|---:|---:|
| raw |10223|9752|10225|472|
| 1 |10202|9759|10243|463.5|
| 2 |13611|12727|13651|904|
| 3 |17193|15825|17216|1379.5|
| 4 |20403|18637|20413|1771|

D end-to-end committed rates first/next/raw (tok/s): 142.9/115.8/96.6 → 154.1/123.8/101.7 → 142.8/116.1/96.9. Only one B bracket. Raw gain larger than discounted 300 us forecast. Do not extrapolate these to Q5/1M or stacks. No install or promotion.

## Attribution, not per-kernel device measurements

`mri/1227` uses Q5 at context 1048576 even for short positions. Card 0 at 8K over 12 sparse layers, M1→4 (`8K drafts`): `index_w` 918/1284/1662/2046 us includes `lin_qk` (or `rmq_kM`), one `far_store` and M generic `dense` launches (only 8 waves each). `index_query` 314/433/547/662 us includes one `far_pack` (8 waves) plus M `stripe_query` launches (240 waves each). Omitted barriers within a stamp group preclude additive timing. Raw standalone stamp pair 935.281+312.401 us. `ffn_in` beyond 2048 = split_pick2 (M1) or split_pick2_list (M>1); GEMV is in `ffn_first`. 2047 near, 2048 itself far (512 completed pools but pick 511, append own); 2049 still far. `most` shortens widths at transition. Not a thermal or context-capacity-only dispatch.

Isolated **simulator** d6476e8ccf61, synthetic arrays, us/launch on one card (`query-sim.log`, bulk `parts2.log`, `PARTS=1 ../../sim.sh timeout 180 /srv/dev/projects/irongate/sim/forecast $O/probe4 $O/mod 1` then 4): 11-head lin_qk 8.02, rmq_k4 11.03, far_store raw 16.23 or 22.71 on pool close, M4 close 23.46, dense 36.38–36.59, stripe_query 11.05–12.91, fused query 14.39/18.04 M1/M4. For `far_pack`, only proxy: same kernel 16 groups rather than 2 in `reading_launches.csv` 12.64 us stamped median over 48 card-0 launches. Decode cost unidentifiable, not that number. Failed `parts.log` (unsupported v_cmp_class_f16_e64) excluded in full. At 1M the published 868.6 us is net-of-stamps, not raw card-0 885.4 us.

Q5 dedup, adaptive draft and dispatch variants remain offline. See sprint-1227b/patches/B-0*.md for tests and limits.
