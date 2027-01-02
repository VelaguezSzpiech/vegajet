# Proof `q1-gu-m6z`: Q1_0 6-row Gate+Up with token rows parallelised in grid y

## Finding (`experts/work/cards/q1_hybrid1.log`, Card 1, 150 ms rests, inter=768)
- `vj_ds41_iq1m_gu_m6_f32_q1_0` (coordinator's table kernel) on 21 tasks / 36 row-slots: **91.72 us**.
- Same kernel on 7 shared tasks / 22 row-slots (29% less work, max m_rows=6): **81.36 us** (only 11% less).
- Reason: each 256-thread block (4 waves, 32 output rows) loops serially over the task's `m_rows`
  (up to 6) around 5 table chunks. With 22 rows over 7 tasks only 168 active blocks exist and the
  6-row blocks form a 6x critical path; 21 tasks need 504 active blocks but still carry the same tail.
- The kernel is bit-exact arithmetic: `build(Table, x)` + `rows(...)` per chunk, independent per
  token row. Moving k (token row) out of the serial loop into `blockIdx.y`: task = by/6, k = by%6,
  `if (k >= m_rows) return;` keeps byte-for-byte identical arithmetic and total work while making
  every block one token row (active blocks = 24 * 36 = 864, no 6x tail). Grid x uses
  ceil(max_inter/32)*256 work-items (kernel base = blockIdx.x*32 rows), grid y = 6*n_tasks.

## Forecast
- Work/read floor: 39.8 MB / 842 GB/s = 47.3 us. Old: 91.72 us. Forecast ~70 us (-15 us/layer on
  20 PureM6 mixed Q1_0 layers = -300 us/step; impact block).
- Refuted if GPU output differs from the old kernel, gates fail, or 21-task/36-row time >= 80 us.

## Card status
Wiring committed behind opt-in switch `VJ_FLOW_GU_M6Z=1` (default OFF) until the card probe
`experts/work/cards/q1_rowz1.log` (`build/q1_rowz_probe`) confirms exactness vs
`vj_ds41_iq1m_gu_m6_f32_q1_0` and a median below 80 us on 21 tasks / 36 rows. If the probe
refutes the forecast, this switch and kernel are removed.
