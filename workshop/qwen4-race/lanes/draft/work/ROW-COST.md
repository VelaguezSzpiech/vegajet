# What one extra verification row can cost (DERIVED)

Reproduce: `nice -n19 python3 -B work/rowprice.py` (rowprice.log). The CSV has no routed IDs. U is expected distinct loads, not a counted quantity; independence across rows is particularly questionable for adjacent tokens. Don't interpret a regression coefficient as hardware bandwidth.

## Which parts grow?

MEASURED 118K plain critical path in trace_parts.csv: 18.935 ms at 16 chats and 29.575 ms at 30. Subtract and divide by 14: **760.0 µs per extra chat+row**, not 486.2. The fit has 486.2 row + 35.7 chat + 253.6 occupancy = 775.6 µs/added chat. The 15.6 µs difference is fit residual and host/trace scope. A two-point fit cannot identify a pure row coefficient. Regressing each component on the same nine shapes as step_ms does give an additive split (trace_layers.csv, omit layer 40, put the difference to unprofiled elapsed in residual). Columns in µs:

|part|16→30 secant|of 486.2 row term|interpretation|
|---|---:|---:|---|
|Matrix kernels|253.48|104.72|Mixer 82.4, router 34.3, head 29.9, linear in/out 69.7, full in/out 37.1 of secant. If each weight read once, weight bytes for each of these would be constant; activation bytes, dot products, top-k and normalization still grow.|
|Experts up/down|194.15|108.56|126.0/68.2 of secant. Even with perfect reuse, new experts require new loads. Kernel tasks actually share at most four rows.|
|Linear state|60.47|9.30|State read/write mostly scales with chats, recurrence and conv with tokens.|
|Exchange|96.58|67.35|Payload proportional to rows.|
|Full attention|136.38|152.45|Index scan 90.36, scores 30.54, values 12.88, select 2.61. Different query and position for each row even in one chat. KV reuse could lower traffic; not a weight read.|
|Other kernels|18.90|16.92|Mostly n-gram gather, varies by row.|
|Undo and unprofiled difference|—|26.93|12.66 undo, 14.27 residual.|

Rows and U are strongly collinear: separate coefficients even go negative for head and down. This is bookkeeping, NOT a savings forecast. Use measured secants to rank work. Removing all matrix secant (253 µs) is optimistic, not attainable just by reusing weights.

## Break-even with one proposal per chat at 30

Let B be the plain time at 30. Verify time = B + 0.945 + 30*m ms, including the incremental expert cost in m. Refresh on 30(1+p) kept inputs costs D=.394+.07049*30(1+p). Need **m < (pB-.945-D)/30**. Slowest chat with acceptance q needs qB in the numerator but still pays the whole batch D. These are homogeneous expected-throughput targets, not a fairness guarantee.

|p|D ms|m limit at B=30.904|m limit at B=29.2|remaining non-U at B=30.904, windows / global|
|---|---:|---:|---:|---:|
|65%|3.883|509 µs|472 µs|173 / 379 µs|
|80%|4.200|653 µs|607 µs|317 / 523 µs|

Today m=822 µs (486 row term + 336 occupancy). A global 60-row plan could ideally lower occupancy to 130 µs, i.e. m=616 µs. That would leave ~107 µs more to cut at 65% even with B unchanged. Mixer secant alone is only ~82 µs. At 80% this optimistic plan has 37 µs headroom vs the old plain fit, but misses by ~9 µs vs 29.2 ms plain. Refit after scan changes before drawing conclusions. If plain gets the same per-row improvement as verify, the target moves: solving with B(r)=B_old+30(r-.4862) needs non-U r<.179 ms at 65% for global plan. With two windows even r=0 is insufficient under that assumption. Prioritize improvements specific to wide checks.
