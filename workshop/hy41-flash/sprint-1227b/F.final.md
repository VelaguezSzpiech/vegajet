Delivered [DECODE-LONG.md](../../sprint-1227b/DECODE-LONG.md) and four committed patches on `hy41/s1227b-spf`.

| Candidate | Estimated 980K saving |
|---|---:|
| Draft copy index | 0.250 ms per draft round |
| Shared exact INT8 screen | 0.300 ms per four-row verification |
| Raw decode | 0.046 ms simulated, unconfirmed |

Both candidates passed independent IronGate checks and CPU exactness tests. Draft confidence remains 0.80.

**GPU validation is pending.** Coordinator requests are ready in `requests/F-copy.md` and `requests/F-screen.md`. Neither candidate is enabled by default. Production and thermal limits are unchanged.