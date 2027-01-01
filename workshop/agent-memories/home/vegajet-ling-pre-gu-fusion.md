---
name: vegajet-ling-pre-gu-fusion
description: VJ_LING_FUSE_FFN_PRE_GU (202 -> 162 launches) done offline 2026-12-15, GPU speed and determinism unmeasured; where the patch and reusable harness live
metadata:
  type: project
---
`vj_ling_ffn_pre_gu_*` fuses the FFN pre phase, router and routed gate/up of each MoE block (-40 launches/token). Package: `/srv/dev-bulk/vj-swarm-v3/opus-v3-moe-2launch/` (patch, SUMMARY.md, `verify/`). CPU parity and mock-backend checks pass; nothing was run on a GPU.

**Why:** launch gaps are a main cost of the Ling token path, see [[vegajet-ling-launch-accounting]].
**How to apply:** before quoting a speedup, check whether a GPU A/B exists. There is no W4 twin. `verify/parity.sh` is a reusable concurrent emulator (one OS thread per work-group) that also runs the MUBUF K-quant kernels. Kernels with ~14 KB LDS get a 4-wave target and LLVM then schedules for 64 VGPRs: register ties fix that, `amdgpu_num_vgpr` caps do not. Related: [[vegajet-offline-kernel-gating]].
