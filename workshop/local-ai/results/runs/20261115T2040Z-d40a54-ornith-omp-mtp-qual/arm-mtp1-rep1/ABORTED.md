# ABORTED — this arm never ran, and is not a measurement

The mtp1 (depth-1) arm was started at 22:01Z on 2026-11-15 and cancelled at the user's direction before the
engine served a single request. Verified, not assumed:

- `omp-events.jsonl` (83 KB): **1** `message_end` and **zero** assistant messages, i.e. no model response at all.
- `serve.log`: 0 bytes; `serve.pid` 1657705 is dead.
- `engine-mtp1.log` in the parent run directory belongs to the 21:41Z smoke serve, not to this arm.

So there is no mtp1 timing, no mtp1 acceptance and no mtp1 output here. **Do not read this directory as a failed
depth-1 attempt or as an MTP result of any kind.** The paired comparison is still NOT RUN; see
`results/ornith-mtp-omp-qualification-d40a54.md` §4.
