# W44C — M-token verify design (offline)

The briefing's 38.27 ms and bucket costs are starting measurements, not measurements of this patch. Even the requested 4.0 + 2.0 + 2.8 ms savings would leave 29.47 ms before other lanes. A 14 ms end-to-end result cannot be inferred by adding independent best cases.

## Options

1. **Keep the v4/v3 schedules.** Reuse the dense dual descriptor, but still quantize fused inputs in each output tile. Down has just 160 WGs, each serial over the entire union, with a workgroup barrier for every new activation. Split HC publishes an intermediate result and launches again. Lowest scratch cost, limited work deletion.
2. **Selected: register tiles, independent persistent tasks, vector HC.** Predicted fastest safe option: one quantizer per raw input, no cross-CU spins, 240 independent down workers, one HC dispatch per eligible boundary. Spend a bounded local slot buffer and one ordered combine packet to decouple expert tiles. The reduction and prep are charged to the candidate in the benchmark. This is a hypothesis, not a measured ranking.
3. **Grid-wide fused reduction with spinning consumers.** Might save the down combine packet but adds global coordination, reset state and residency risk. Rejected: no forward-progress guarantee for unscheduled producers. Avoid changing the AR wire layout or commandeering a CU for a persistent barrier.

## Mapping and exactness

- **Dense v5:** 24 rows × M, 192 threads, eight lanes per row. Three waves/WG let eight M6 W4A8 groups fit within 64 KiB LDS. A trial at 128 threads produced a compiler occupancy warning for this stage; the three-wave version removes it. W4A4 accepts multiples of 256 columns, including 1280 and both 2560/2816 rank widths. Q8 uses multiples of 512, W4A8 multiples of 1024. Unsupported shapes stay on the v4/v3 fallback. A 4-weight W4A8 burst plus expanded codes spilled in the first prototype. Two banks of 16 activation blocks with vector scale reads and two packed weights at a time remove spills. K order and the XOR 4/2/1 tree match the reference.
- `wq_a`/`wkv` already have a compatible dual ABI and a single pair of quantized input planes. Use it for both codecs even on narrow shards. In verify mode the opt-in exposes that descriptor rather than the scalar-only dual+RMS launch. The subsequent Q/KV RMS pair depends on these outputs; it is **not** the HC input norm and remains separate. Raw fused trunk inputs use one small prep packet instead of repeating their quantizer in each tile. Grouped BF16-input `wo_a` is a distinct 64-lane reduction, not a dense-v4 codec; retain the staged WoA v3 prep/compute pair rather than change its sum order.
- **Down v5:** a wave compacts live expert IDs plus original per-token slot masks, including duplicates. Worker `i` processes `i + 240*j` over `(union + shared) × 160` tiles. Every octet issues the packed K triplet once and reuses it across owners. The Q3 fourth dword stays inside its row. Inactive slots alone are cleared. Seven slot-major FP32 planes take 860,160 B at M6; one 64-thread/WG vector pass combines them in original slot order into plane zero. The normal AR packet consumes that contiguous image. The scratch interval is checked in full, reused only between ordered phases. Replay patches the compute packet, not the combine. The original pruning selectors remain optional; the lossless path enables neither.
- **HC:** one grid of 25 × M WGs (100 at M4, 150 at M6) for the 60-CU device. Twenty-four dot WGs per token elect the final Sinkhorn wave without waiting. The independent collapse WG reads the previous `pre_in`, computes four contiguous columns per lane, keeps the ordered RMS tree and rereads only its own temporary vectors. Eight lanes pack each Q8/Q8_1 block. This removes the split output launch, not the preceding AR. Sites already using combined HC save no launch. The verdict/status checks and the separate pre-stream contraction are retained.

## Card-0 parity failure follow-up (offline)

The first screen failed at byte 20,480, the start of token 1 in the 5,120-row FP32 output. The benchmark's prep launch defaulted to `grid.y = 1`, but the quantizer takes its token from `blockIdx.y`. Dense itself still processed all `M` tokens, so token 1 was written using uninitialized code/scale scratch, not skipped by the output grid. Production already passed `grid.y = M`. Both launchers now use `quant_grid()` and prep checks both dimensions. `core/vm_ds41_dispatch.cpp` selects the opt-in variants; production packet geometry is built in `core/vm_engine.cpp`.

M=2..6 launch/stride audit (X in workgroups here; production packets multiply X by threads):

| Path | Grid (X, Y) | Token layout |
| --- | --- | --- |
| Dense prep | `(K/256, M)` | FP32 input uses the descriptor stride. Packed codes use `K/2` bytes per W4A4 token (`K` otherwise); the scale plane follows all `M` code rows and uses `K/4` (`K/8` otherwise) bytes per token. |
| Dense GEMV | `(ceil(rows_a/24) + ceil(rows_b/24), 1)` | The M4/M6 tile handles tokens internally, staging by code/scale stride and storing by each output's own token stride. |
| Down compute / combine | `(240, 1)` / `(20*M, 1)` | Workers cover expert/row tiles, with seven activation slots per token and six routed entries. The combine grid covers `M*5120` values once, reading the seven planes at `M*5120`-value intervals and writing plane zero for AR. |
| HC v2 / split baseline | `(25, M)` / `(25, M)` then `(21, M)` for enabled outputs | Y selects the token's four input planes, scratch row/raw image, arrival counter and output slices. Coefficients and norm weights are shared. |

The gfx906 rebuild and CPU parity test passed. An isolated CPU build forcing prep Y=1 failed the new grid assertion (`build_w44c/w44c-grid-negative/result.log`). Dense v5 was the only SOL object whose hash changed; its ISA audit passed without flags. The rebuilt down v5 audit also passed, and HC v2 retained its informational load/wait flags. Logs and hashes: `build_w44c/w44c-fix-{build,strict,cpu}.log` and `build_w44c/w44c-fix.sha256`. Card-0 parity still needs a coordinator rerun.

## Measurement decision

Use `build_w44c/vj_bench_verify_sol_v2 build_w44c/hsaco` only under an authorized Card-0 lease. It compares all images byte-for-byte at M=2..6 and alternates event batches at M4/M6. The ~2 s budget is timed GPU work, excluding setup, copies and parity. Rotations: eight full dense images per codec, four complete down images, twenty HC matrices, each rotation >32 MiB. GB/s is logical weight bytes per dispatch sequence, not a hardware counter. Reject on any output/status mismatch; inspect each shape, not just a mean. Require measured speedup before a full model load. Then compare identical prompt/token IDs, verify acceptance, TP=3 time, dispatch counts and per-bucket X-Ray with the other lanes individually and together. Those lanes are not in this checkout; the patch does not change GU selection, AR packet ABI, or CSA selection.
