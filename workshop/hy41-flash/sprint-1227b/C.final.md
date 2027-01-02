**Session C: KEEP paired 128-row reader.**

- **Measured:** 7,702 fresh tokens in 17.414 s, versus 19.518/19.774 s baseline A/B/A. Throughput rose to **442.3 tok/s (+12.8%)**.
- **Exactness:** All 1,546 generated IDs and three logit hashes matched; 6/6 recall. Peak memory increased only 6 MiB. Heat limits unchanged.
- **MRI gap:** The 177 ms sample excluded a 1.5-second rest and skipped normal breaks. Historical deep throughput was 215.8 tok/s; the remaining timing difference cannot be attributed precisely from existing logs.
- **Patches:** `6eb7c7fb`, `f0de45c8`, `32c04771`. Sparse attention and selection optimizations remain separate, pending paired measurements. M256 deferred for memory.

**Next:** D integrates and certifies the paired reader. Deep candidate performance remains unmeasured.

Reports: `spc/work/RESULTS.md` and `spc/work/ACCOUNTING.md`.