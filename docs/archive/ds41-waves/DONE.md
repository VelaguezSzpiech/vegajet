# DONE
- Branch `w16/w16-luna-moe-q2-fastload`: bounded `VJ_FAST_LOAD_THREADS=4` expert/transcode parallelism.
- Added Q3→Q2 worker exception and geometry guards.
- Added fused Q2 inline activation quantization and ABI flags.
- Added CPU bit-exact Q2/Q8 fused quantization parity coverage.
- Recipe D dry-run passed with the 13 requested hybrid layers.
- Dry-run reported `0` bad descriptors and `TokenPlan::missing = 0`.
- Strict gfx906 gate passed: 39 VGPR, 0 spills, 5140-byte text, `lds_dword=0`.
- CPU targeted CTest, privacy audit, and cold-loader tests passed.
- No GPU runtime tools, `/dev/kfd`, or shared-repo files were used.

## W27: verify attention cache and Router V2

**Solo Run 32 diagnosis.** The archived `S3M_verify_m4_batch_router_solo.log`
reports 126.55 ms/step and 60/60 accepted; `S3L_verify_m4_host_fast_solo.log`
reports 66.74 ms/step. The legacy batched Top-6 ELF loaded in S3M matches the
rebuilt legacy ELF byte-for-byte (`9b8357e9…`). Its six `v_readlane_b32`
outputs feed `v_cvt_i32_f32` and then `v_cvt_f32_i32` before accumulation:
`__builtin_amdgcn_readlane(my_raw, j)` numerically converts the FP32 score to
an integer and back. The denominator sums truncated scores, not the original
scores (six logits of zero give a denominator of `1e-20`, not approximately
`4.995`). The selected IDs for the same logits are unaffected, so accepted
IDs alone do not rule out corrupt route weights. V2 preserves the score bits.

`grid=(61440,M,1)`, `block=(256,1,1)` passes `check_workitem_grid`. The
legacy logits ELF's implicit block starts at 64 B, exactly where
`submit_prebaked_impl` writes the grid counts. Grid changes may make a
prebaked template cold; `grid_y > 1` is not a fallback condition.
`batch_boundary` does not disable `FAST_VERIFY` or `VERIFY_HOST_FAST`:
those predicates are independent, and a declined promotion uses the existing
schedule. V1 logits did dispatch `240*M` WGs per layer and repeat the GEMV
weight loads for every token, despite saving launches. The S3M log has no
per-kernel timings, route-weight dump, or verify submission/MRI trace; it
cannot establish which effect accounts for the 59.81 ms wall-time delta.
The bitcast defect is confirmed, but attribution of the full slowdown is not.

**Changes.** Cached batch-attention runs patch only the two base positions
and the source VA of each pre-write undo copy. The key separates the
batch-attention and Split-KV regimes. `VJ_DS41_VERIFY_ROUTER_V2=1` opts into
a matched 5120×136/stride-384 logits and unpruned R3/K6 pair on TP3. Both
objects remain unopened by default. Eligible M=2–6 windows use one weight
pass per expert and two launches per layer. Measured HBM traffic, GPU parity,
and latency deltas still need live validation; this task ran offline only.
