Implemented and committed as `c8cbdc23` on `hy41/s1227b-spg`. Off by default.

- Bounded RAM slots and encrypted, verified disk checkpoints.
- Exact token and configuration matching, session isolation, corruption fallback.
- Shared system/tool prefixes, edited-history reuse and parallel sub-agent support.

**CPU stand-in results using recorded agent transcripts:**

| Prompt | Initial read + save | RAM hit | Restart hit |
|---|---:|---:|---:|
| 64,924 tokens | 43.79 s | 1.64 s | 2.49 s |
| 197,307 tokens | 130.70 s | 2.93 s | 5.63 s |

Seven-turn replay skipped 60.8% of prompt tokens. Restart, corruption, isolation and sanitizer tests passed.

**Deliverables:** `sprint-1227b/MULTI-SESSION.md`, `patches/G-01-sessions.patch`, and `requests/G-sessions.md`.

GPU parity and NVMe performance remain unverified. Disk testing used the approved SATA build drive. Production is unchanged.