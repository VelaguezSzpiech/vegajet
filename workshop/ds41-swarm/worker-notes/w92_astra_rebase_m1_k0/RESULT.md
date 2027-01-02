# M1 k=0 rebase — offline PASS

Base: `ead8ab7570b8cf3bab8444f1b542f80d1b1a4b79` in isolated `src/`. Resolved six conflicts. `lane.patch` preserves M2/M3 Ultra selection and raw WoB checks, routes M=1 to singleton dense/router symbols before dense-pair selection, retains MOE_PREP_FUSE width guards and enables HOST_ZERO for explicit one-row verify, not ordinary prompt tails.

## Checks

- `git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check "$PWD/lane.patch"` and `git -C src diff HEAD --check`: exit 0. No shared repository edits.
- `clang++ -std=c++17 -DVEGAJET_CPU_ONLY=1 -DVEGAJET_VULKAN=0 -DVEGAJET_BUILD_ROCM_PATH='"/opt/rocm"' -I. -Iinclude -I../../w87_opus_parity_and_k0/build_fix/generated -fsyntax-only $(git diff --cached --name-only | grep '\.cpp$')` from `src/`: all 9 changed C++ files passed (`syntax.rc`, `syntax.log`). Privacy audit passed.
- `bash compile.sh`: rebuilt all 9 gfx906 objects from rebased sources. Byte-identical to W90. All 19 kernels passed `src/tools/vj_strict_gate.py --max-vgpr 40` and each appears once in `ops/kernels/hsaco_gates.txt`, including the three M1 dense entries and M1 macro router. `python3 audit.py` passed ELF, kernarg, LDS, spill, scratch, text and instruction checks. See `gates.log`, `manual.log`, `SHA256SUMS`.
- Ran `cpu.sh` and `oracles.sh` with `VJ_DS41_VERIFY_M2_ULTRA=1 VJ_DS41_VERIFY_MOE_PREP_FUSE=1 VJ_DS41_VERIFY_HOST_ZERO=1`, using existing W87 CPU archives for dependencies. Synthetic TP3 parity: 32/32 IDs and FP32 body bytes equal against M=2/6 row zero; 14/14 mixed-schedule tokens, no scalar submissions in five M1 steps. CPU oracles and all 2716 cascade checks passed (`cpu.log`, `oracles.log`).

No GPU execution. Synthetic tests do not establish live fusion coverage, model parity or performance. `hsaco/` is the requested nine-object subset, not a full install; rebuild other objects depending on changed headers before deployment.
