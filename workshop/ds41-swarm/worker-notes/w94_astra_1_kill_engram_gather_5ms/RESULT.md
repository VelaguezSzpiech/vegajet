# DS41 Engram FAST — offline result, e87223d

**Opt-in: `VJ_DS41_VERIFY_ENGRAM_FAST=1`** alongside the existing verify settings. Host-only patch `lane.patch` (SHA-256 `67263d00a87bea7e6735a3079c9c5410ec97561bcd8333cdce0239964bd428ba`). No kernel, HSACO, ABI, or gate registry change; `hsaco/` is empty. No GPU execution. **Partial performance result: cold M>1 still waits for unknown draft rows. Neither live latency target is proven.**

## Root cause

- `core/vm_engine.cpp` (`step_batch`, `prefill_chunk`): HEAD already starts one T0 batch after draft. The second prefetch is idempotent. `gather_engram_read` raw branch set path/async but returned before collecting LRU/read counters. All-zero MRI fields were uninstrumented, not evidence of no disk activity. No individual historical step's hit rate is recoverable from that trace.
- `core/vm_ds41_engram_host.cpp` (`rows_batch_raw`) calls `await_layer_engram`. In `core/vj_engram_t0_prefetch.cpp`, threaded submit is asynchronous to the caller but `wait_submit_done` can wait for the **whole** inline `io_uring_enter`, then CQ reaping/waits, assembly, LRU insert and row copies remain. A cold token can request 24 columns × 2 layers × 2 windows before dedup. The fixture reproduced ms-scale width-dependent latency. A separate condition-variable lost-notify window was possible; fixed both predicate publications, not claiming this explains the trace.
- `VJ_DS41_VERIFY_HOST_ZERO` enables coalescing/image reuse, **not** staging. `VJ_DS41_VERIFY_ZERO_HOST` enables raw GPU decoding, implies async and excludes decoded `ENGRAM_WARM`. `ENGRAM_ASYNC` can also enable staging. When `batch_ready()` is false, even `ONE_SUBMIT` normally retains the layer cuts. The raw route already has the T0 LRU. A ready batch can bypass cuts; M=6 alone proves nothing about readiness. `submit_ms` sums host submissions minus KFD preflight; waits are separate `gpu_wait_ms`. Gather overlaps issued GPU work on the old staged route. Do not add these times as guaranteed savings. MRI `chunks` counts capacity slices, not necessarily Engram subranges; inspect per-rank packet reports.

## Patch

- Start the known `next` root at its actual position before neural DSpark. Keep the ticket through the k=0 probe exit. Identical M=1 reuses it; M>1 drains it into the existing row LRU, then plans the exact final IDs/history. No guessed suffix or new thread/cache. No proposal means no draft window. Failed reads cannot populate the LRU and a failed CQ wait quarantines the ring.
- Linear FAST verify joins after expansion and before flush, removing the two Engram cuts, not the normal queue capacity or diagnostic slicing. Under ZERO_HOST, borrow validated contiguous T0 layer views through broadcast flush instead of copying M raw rows to scratch. This is **not** GPU zero-copy: existing upload staging, image checks and FP8 decoder remain. Tree scheduling and streamer fallback retained. Cold one-submit can sacrifice GPU overlap; keep opt-in.
- Raw MRI now records the final batch's unique hits/misses, windows, bytes and scratch copies. A separate earlier root ticket is not counted in the final batch; its drain time is included by extending gather timing to the early `step_batch` prefetch. `engram_async=1` denotes T0, not three chunks. `fast-t0-raw` identifies FAST views.

## Fresh evidence

`bash verify.sh` from the work directory (see `verify.log`): clang++ engine syntax and host CPU builds passed, `test_vj_ds41_engram` and `test_ds41_engram_async_split` PASS, privacy audit PASS, diff check and `git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check` PASS on e87223d. Independent synthetic file-byte oracle checks both layers, all 264 bytes/column, M=1..6 cold and repeated, suffix rollback, mismatched views, flipped scale bit and short-read/re-arm. No end-to-end GPU token parity claim.

`bench.cpp` / `bench.log`: 40 interleaved samples per cell, synthetic folded O_DIRECT shard, 24 columns, host time including kickoff and join, excluding a **modeled 1.5 ms sleep** for draft. No GPU expansion, upload or submit. Mode 0 uses patched normal reader with no early root, mode 1 early root + views, mode 2 same after explicit warmup. Median ms:

| M | normal | FAST cold | FAST warm |
|---|---:|---:|---:|
|1|1.534|0.066|0.013|
|2|2.949|1.338|0.031|
|3|4.310|2.981|0.039|
|4|5.328|4.079|0.046|
|6|7.830|6.674|0.059|

An eight-worker pread experiment regressed and was discarded; buffered I/O was also not retained. The final patch keeps direct io_uring. Only the root is knowable before the proposal; new suffix misses still cost real storage latency. Coordinator should A/B identical Prose/Code tokens and wall time, compare cold vs warm separately, confirm 505 vs 12+165+328 packets per rank on the cited plan and measure submit time. The cited single-submit 0.635 ms itself exceeds 0.3 ms; removing cuts alone cannot promise that target.
