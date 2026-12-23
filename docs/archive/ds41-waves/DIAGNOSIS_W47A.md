# W47A — what limits the burst

The width is the number of **verifier input rows**, not the number of speculative proposals. Row zero consumes the root. A 12-row verifier can test 11 drafts and return a bonus prediction. The cascade's legacy plan still chains lean passes when wide verification isn't configured. Enabling only the cascade budget does not widen the hardware path.

## Correctness hazards

- **72 routes do not fit in a Wave64 ballot.** One candidate per slot competes for first occurrence. A 16-bit token set and twelve six-bit masks retain duplicates and the original slot order. Shared owns every token and clears inactive GU outputs. Down ignores zero-probability routes, writes seven separate FP32 planes, then folds slots 0 through 6 in order. The schedule never changes a sum's association. Wide verification bypasses approximate selection and does not provide a Q2 MoE implementation.
- **Fixed-width storage is not interchangeable.** The wide objects get separate symbol names. The split HC verdict prefix stays at offset zero, but its statistics and raw rows are sized for twelve. The router's write-only k_eff area must not dirty counters 8–11 when a short pass precedes a wide one. The head's double-buffered wide payload lives after the small one in the unused fourth peer slice. At 12 rows, a 512-row legacy descriptor would demand 120 flags; 1,024 rows need 60. The actual split AR still polls once per column tile.
- **A wide row can cross a cache cut or overwrite an earlier query's ring slot.** Cache masks are 16 bits, split-KV scratch scales with verifier capacity, and long attention retains the undo image selection. Indexer operations outside the existing six-row promotion still execute per token inside the same verify window.
- **A sizing pass is not proof of dispatch unless the verifier remains enabled.** No weight upload means no plane table. For a wide metadata-only allocation, derive a codes/FP16-scales split only when the exact rank-local byte count matches one of the two supported layouts. This keeps the promoted trunk binder active without inventing allocations. The test checks the armed width, scratch and receive buffers, not only creation of the engine.

## Resource and performance risks

The first GU implementation spilled 20 bytes. Computing gate and up separately and shortening live address ranges removed the spill. The tradeoff is repeated activation staging and barriers. Dense uses 256-column stripes and two banks. Down re-forms the expert schedule per persistent worker, retaining three weights across its compact owner loop. The head caches only 24 blocks per row and bounds the grid by CU count for the in-kernel barrier.

The hard gates are distinct from `--audit`, which is diagnostic. The wide compute symbols have low x4-loads-per-wait flags (GU 0.56; down 2.00; head 0.22). No wide symbol has a terminal-drain or hazard flag. The shared RoPE, split reducer, micro and legacy M4/M6 MoE objects have terminal-drain diagnostics; do not treat the audit as a clean performance or memory-ordering certification. Check actual device output and timings before promotion.

## Coordinator follow-up

Under the normal rig policy, run the Card-0 benchmark built as `build_w47a/vj_bench_verify_m12`. It compares synthetic cold rotations of dense, GU, down/combine and HC, not BAR0 or complete model throughput. Then compare scalar and wide TP3 predictions and rejected-tail replay, including 6→12→7 transitions, position 128 crossings, and a long wrapped context. Measure the short-window arms separately. No hardware run or extrapolated tokens/s is part of this offline result.
