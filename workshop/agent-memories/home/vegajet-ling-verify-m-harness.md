---
name: vegajet-ling-verify-m-harness
description: "Where the current offline parity + engine harness for Ling M-token verify kernels lives, and its traps"
metadata:
  type: reference
---

Offline checks for `vj_ling_verify_m.hip` (batched M=2..4 verify), newest copy as of 2026-12-15:
`/srv/dev-bulk/vj-swarm-v3/opus-v3-mtp-w4-batched/verify/` (Q8 + W4 dense, fused `ffn_post_kq_m`; emulator shim with MUBUF loads and ds_swizzle, which older shims lack).
- `harness.sh` links prebuilt libs from `/srv/dev-bulk/vj-swarm/opus-mtp-250/test/lib`; the GGUF fixture is in `/srv/dev-bulk/vj-swarm-v2/opus-batched-verify-kernels/build/fixture.bin`.
- Trap: compiling `vj_ling_kq_moe.hip` twice (Q8 and `-DVJ_LING_DENSE_W4`) into one test binary merges the inline bodies (ODR), so one reference is silently wrong; rename the body with `-Dffn_post_kq_body=..._w4`.
- Trap: the emulator deadlocks when a tile's row count is not a multiple of 8 (real d_model always is).
- The fused tail only appears with `VJ_LING_FUSE_DOWN=1`. GPU speed was unmeasured when written.

Related: [[vegajet-offline-kernel-gating]], [[vegajet-ling-launch-accounting]]
