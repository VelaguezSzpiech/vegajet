# DS41 KV compressor — offline handoff

**31 → 4 compressor dispatches (−27)** in the synthetic TP3 M=1 plan (621 → 594 total). Owners: 2, 8, 14, 20. All eight query/proj/score-select sequences remain in the full plan. No GPU execution, hardware occupancy, token parity or latency measurement. The estimated saving is unverified.

## Schedule and audit

The old tail has a multi-WG grid but `vj_ds41_tail_fused.hip:644` serializes the whole compressor on WG0. The ledger reports 156 → 363 µs/layer (0.43×). `vm_lower_ds41.cpp:2229–2258` and `vm_engine.cpp:8027–8054` require **128×512** `attn_k` on Q8 of the normalized, **unrotated** latent, not 128×5120 on the incoming activation. It cannot run alongside the first two projections.

60 × 256 threads stripe 8-row tiles across value and optional gate, retaining split-K's five ordered chunk sums. Ratio-2 even positions only persist the first pair of pool planes; the incomplete cache row is invisible. On completion all 60 publish and only 17 wait (bounded, status bit 2 on failure). They replicate the pool/RMS in LDS; 16 compute eight key rows each, one packs cmp. Last arrival normalizes/rotates/packs ikey and resets counters. No assumption of guaranteed one-WG-per-CU placement. Counters require ordered per-rank dispatch; reset sequence after any timeout.

## Integration

Copy `vj_ds41_kv_comp_fused.{hip,hpp}` into `ops/kernels/`, apply `vm_engine.cpp.diff` (includes lowering and toggle) and `registration.diff`, reconfigure/rebuild the host and HSACO manifest. Enable `VJ_DS41_KV_COMP_FUSE=1` (default off) on the scalar `VJ_DS41_ZERO_VM_BLOCKS=1` path. Fast prefill, verify, active DSpark, existing fused tail and unsupported shapes retain their original lowering. Full-rank two-plane Q8 and F32 norms required. Query RoPE remains in the existing path. The replay context also clears the skip bit at 512 even without CSA/WOA fusion; this correction applies whenever short-index skipping is enabled.

## Evidence

- `gate.json`: gfx906, 35 VGPR, 55 SGPR, 7,828 B LDS, 7,936 B text, zero scratch/spills/MUL32/hazards. Strict gate passed with staged manifest and 112-byte kernarg map; ELF hidden block count at 112. Advisory `low_x4_per_wait=0.30` remains.
- `oracle.cpp`: 65 bitwise synthetic CPU cases including 510–513 and 65536–65537; `./oracle corrupt` rejected cmp byte 127. Uses repo split-K, key GEMV, scalar pool, RMS, RoPE and fast FP4 CPU references, plus mode-4 quant math and a separate wave-order pool model. Tests visible rows and persistent pool, not stale incomplete slots or device synchronization.
- `plan_test.cpp` uses the repository raw-index fixture with corrected source IDs/ratios. Both patched host translation units passed syntax checks. Both diffs passed `git apply --check`; repository privacy audit passed.

Reproduce CPU checks from this directory after staging patched host files in `stage/core`:

```sh
export VJ_ALLOW_GPU=0
R=../repo
g++ -std=c++17 -O2 -ffp-contract=off -I$R -I$R/ops/kernels oracle.cpp -o oracle && ./oracle
g++ -std=c++17 -O1 -ffunction-sections -fdata-sections -Istage -I$R -I$R/include -I$R/build-gpu/generated plan_test.cpp stage/core/vm_lower_ds41.cpp -Wl,--gc-sections $R/build-gpu/libvegajet_core.a -fopenmp -o plan_test && ./plan_test
```
