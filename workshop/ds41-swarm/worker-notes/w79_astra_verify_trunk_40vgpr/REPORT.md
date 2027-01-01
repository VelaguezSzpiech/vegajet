# gfx906 verify trunk — offline candidates, not silicon results

**Five replacement objects, 12 entries.** All pass the repository manifest, ISA scanner and `vj_strict_gate.py` with **40 VGPR / 12,288 B LDS** limits, zero private segment, VGPR/SGPR spills, FLAT and `s_bfe_i64`. The largest complete ELF `.text` is **15,952 B**, including alignment, not just the largest function. No launch, stride, host dispatch or ABI changes. `hsaco/` is the candidate set; `SHA256SUMS` uses sha256, decimal bytes, basename. `before/` is for comparison only, not for deployment.

**Recommendation:** time chain and attention individually first. WoA and dense need separate A/Bs; do not assume the whole set is faster. No GPU runtime, model inference, hardware counters or live token comparisons were used.

## Exact offline results

Before = rebuild from the supplied working tree, not clean HEAD. All five baseline objects byte-match `../repo/build-gpu/hsaco` at verification (`gate.log`). This includes the W77 chain6 path. After = `verify_trunk_40vgpr.patch` on those sources. TheRock 7.12 `hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none`, plus `-mllvm -disable-machine-licm` for dense, unbundled hipv4. All pairs below are before → after. Instructions exclude inter-symbol padding; text is symbol bytes.

| Entry | VGPR | SGPR | LDS B | text B | static instructions | VGPR waves/SIMD | resident WG ceiling/CU |
|---|---:|---:|---:|---:|---:|---:|---:|
| AR post v5 |39→39|48→48|1096|3636→3656|716→720|6→6|6→6|
| WoA v3 |32→36|59→59|0|3176→3176|617→617|8→7|8→7|
| WoA prep |12→12|20→20|0|836→836|163→163|10→10|10→10|
| macro chain |41→40|57→57|10560|14132→14288|2542→2551|5→6|5→6|
| macro attn |42→40|56→55|11380→10356|6036→6100|1212→1219|5→6|5→6|
| dense M4 W4A4 |39→37|43→52|2576|2768→1768|515→354|6→6|8→8|
| dense M4 Q8 |36→36|48→44|2304|2256→1768|399→335|7→7|9→9|
| dense M4 W4A8 |37→35|44→44|4608|2984→2668|498→457|6→7|8→9|
| dense M6 W4A4 |39→39|43→52|3856|3536→2184|650→432|6→6|8→8|
| dense M6 Q8 |38→37|48→44|3456|2996→2292|525→429|6→6|8→8|
| dense M6 W4A8 |38→38|44→48|6912|3732→3412|626→584|6→6|8→8|
| dense quant |27→18|28→30|0|4028→1360|723→252|9→10|16→16|

Module `.text` B: AR 3636→3656; WoA 4200→4200; chain 14132→14288; attn 6036→6100; dense 22716→15952. The original dense *module* exceeded the requested size despite every entry fitting. See `isa.tsv`, `isa/`, `baseline.gate` and `gate.log`. Static counts include both sides of branches; loop compaction does not remove mathematical operations.

Occupancy is a theoretical ceiling. gfx906 has four SIMD/CU, 256 VGPRs per lane per SIMD allocated in multiples of four and at most ten wave64s/SIMD. **Six waves/SIMD means 24 waves/CU, not 240.** WG estimates additionally apply 64 KiB LDS rounded per group to 512 B, 16 WG slots and whole waves (256 threads here, 192 dense, 32 quant). A 32-thread quant WG uses a half-full wave, capped at 16 waves/CU by WG slots. Grid size further limits actual residency: e.g. AR launches only 40 WGs. The VGPR gate does not guarantee six *active* waves/SIMD.

## What changed and where it could lose

- **Attention:** `blockIdx.z` already denotes one live token. No M12 padding to cut. At 64 heads split 22/21/21, M4 has 88/84/84 WGs per rank and M6 132/126/126; 24/16/24 gives 96/64/96 and 144/96/144. Raw `sol_csa` uses four groups per head for one query, unlike one group per head per verify row, and verify also handles causal undo and emits WoA Q8. Thus 22 vs 38.5 µs is not a like-for-like latency comparison. Replaced the selection LDS array with one direct uniform index per selected row (identity short path reads none), dedicating 1 KiB to scales instead of aliasing the merge planes. Barriers 4→3. Fused Q8 max/sum use fixed XOR8/4 swizzles and XOR2/1 DPP; static bpermutes 10→2. Dot tree, online softmax, BF16 and RoPE order unchanged. Non-identity long selections may pay more dependent load latency. Short grids may never reach the improved residency ceiling.
- **Chain:** baseline already projects six columns when `fast_ok` holds. Assign one block to each of 240 staging threads at K=1280 instead of two loads on some threads while five weights are live. Uniform M≤4 cut skips two dot columns (120→80 DOT8 per active projection lane at K=1280); M6 still does 120. Keep fallback for larger widths. DPP replaces the final two XORs of each octet, reducing static swizzles 54→18 and LGKM waits 149→113. The new /40 mapping adds address arithmetic. Fast projection still has two barriers including output exchange.
- **WoA:** M>6 build left on its old path. For each live token issue both x4 code loads and the x2 scale/sum before using the first half, rather than waiting on the low dot before the second burst. Old compiler already merged the two metadata loads; the gain sought is overlap, not fewer loads. Same 48-byte stride, 40 live bytes, six-token static DOT4 count 48 and same reduction. Risk: 8→7 register-limited waves/SIMD. Reject if this outweighs the increased concurrency.
- **Dense:** M4 and M6 already had separate entries. Distribute one activation block per producer across up to 192 threads. W4A8 still loads two x4 vectors per block but uses a scalar scale per lane; M6 static VM waits 8→4. Octet XOR2/1 use DPP. W4A4/Q8 retain the unrolled weight burst but rotate registers through a single dot body to fit the module. K order and ragged W4A4 checks retained. Quant uses all 32 launched threads over two steps. Watch W4A4 loop/move overhead, quant latency and W4A8 scale traffic. Evaluate the full dense module, including quant.
- **AR:** skip only the initial abort broadcast on uniform `write_out==0`, where `reject_partial` is false. Successful path executes 2 rather than 3 barriers there, still 3 on `write_out!=0`. Thread zero builds the descriptor and first reads it after the mandatory pre-publish barrier. HC weights already stage during push. Kept 40 tiles, drain, system release/acquire, epochs, timeout, sticky status, L1 invalidation, post-poll barrier and receive ordering. No speculative payload reads. Wire latency may mask this entirely.

## Projection, not a benchmark

The supplied six times sum to 10.115 ms (headline ~10.13). An illustrative M6 scenario uses 5% chain, 3% attention, 6% WoA, 3% dense W4A8, flat W4A4 and flat AR. Multiplying by the supplied totals gives **0.079 + 0.046 + 0.117 + 0.053 + 0 + 0 ≈ 0.295 ms saved**, or **9.82 ms** for the listed calls. These are assumptions for prioritizing A/Bs, not fitted predictions or a positive lower bound. If only chain/attention realize those assumptions, savings are ~0.125 ms; 5% regressions in WoA and both dense entries would more than erase that. No credit for M4 pruning on M6. Measure synchronized 40L token parity, each module separately, and total verify time including quant before retaining any replacement.

## Verification and reproduction

- `bash build.sh hsaco macro_attn macro_chain dense_v5 woa_v3 ar_post_v5`; `bash gate.sh`; `python3 stats.py`. Manifest and kernarg checks used the repository tools. Explicit bytes: AR 128, chain 272, attn 192, WoA/prep 56, dense 104, quant 40. When present, hidden block count starts at that offset; ELF notes in `tmp/*.notes`. `audit.log` is a separate **advisory** audit, not a pass of `--require-audit-pass`: drains OK, zero hazards, low x4/wait flagged except prep.
- `bash cpu.sh` (`cpu.log`): chain against M12 M1–6, zero mismatches including 73,728 M6 outputs; intentional K-order corruption caught 73 mismatches. SOL v2 dense/dual M2–6 exact, 308 AR replays including abort/timeout, macro replay M2–12 exact, GU/WoA TP3 within the repository's 1e-4 WoA tolerance. Attention runs the numerical portion of `test_ds41_verify_batch_attn.cpp` with the direct-index branch selected in the CPU twin: exact BF16/causal/undo at positions 20, 126 and 1150 for M4/M6. `python3 lanes.py` checks DPP/swizzle maps, quant ownership, and 1,280 exact WoA integer dots plus bad controls. These tests cover operator outputs, not GPU synchronization, PCIe coherence or end-to-end generated tokens.
- `git -C ../repo apply --check "$PWD/verify_trunk_40vgpr.patch"` passed on the supplied working tree. Apply there, not to bare HEAD: upstream chain6 header/test were untracked. The patched isolated source mirror passed `bash tools/privacy_audit.sh` (`privacy.log`). No shared repo edits.
