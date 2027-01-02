**Both candidates passed the 8K paired screen against B-01.**

| Pass | Baseline | Candidate | Saved |
|---|---:|---:|---:|
| Raw | 9.756 ms | 8.839 ms | 917 µs |
| Verify M=2 | 12.743 ms | 12.484 ms | 259 µs |
| Verify M=3 | 15.854 ms | 15.325 ms | 529 µs |
| Verify M=4 | 18.634 ms | 17.705 ms | 929 µs |

All 1,546 token IDs, three best-logit hashes and 6/6 recall matched. Raw throughput improved from 101.6 to 111.7 tok/s.

- **B-05 `4446b5bc`:** batched sparse attention with independent KV regions. The original 12→48 launches accounted for 1.49 ms of growth at both 8K and 200K.
- **B-06 `304b04fb`:** restored optimized single-row dispatch beyond 2,048 positions.
- **Dropped:** Q5 deduplication peaked at 58 µs simulated savings, below threshold. RMQ and far_store were already batched.

D has both patches and committed proofs. Integrated CPU replay passed 53 cases through 1M and the full exchange-tag cycle. Deep device performance remains unmeasured.

Evidence: `spb/work/ROUND2.md`.