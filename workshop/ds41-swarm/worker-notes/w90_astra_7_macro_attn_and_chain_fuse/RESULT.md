# Verify attention: gfx906 drop-in candidates

**Offline validation passed. The 1.0–1.8 ms/step target is unmeasured.** No GPU execution, device access, full CMake build or live model test. `lane.patch` passed `git apply --check` against `/srv/dev-bulk/vj-ds41-swarm/repo` HEAD `7fd95c81aa7b2ba27e8cb56ab7a38d36ea2184e5`. Patched isolated clone: `src/`. Compiled objects: `hsaco/`; hashes: `SHA256SUMS`.

## Changes and tradeoffs

- `core/vm_lower_ds41.cpp` constructs the Q-B/RoPE/ring and CSA graph. Verify packing is in `core/ds41_dispatch_hot.cpp`; `core/vm_engine.cpp` calls `fold_chain` and `fold_woa` in `core/ds41_verify_macro.hpp`. The split object comes from `vj_ds41_csa.hip` part 6, not a standalone split source. No VM, ABI, grid or launch-count changes. The Q tiles and ring writes originate in separate workgroups; a block barrier cannot make them visible to an attention consumer. The existing dispatch boundary remains.
- Chain: for M≤4, cols=1280, skip two padded rows in each of five projection blocks (80 vs 120 dot8 calls per thread). Same per-row reduction. The object rises from 32 to 38 VGPR; **benchmark this object separately**, especially at M=5–6 where there is no dot saving. The optional flat chain path is unchanged.
- Short and split: prefetch one packed 64-bit window row per lane ahead, resolving undo ownership before each load. Retain the packed 32-bit E2M1 read and reuse the E4M3 scale LUT. Keep LUTs separate from the merge planes and recompute ordered merge weights locally. Two workgroup barriers instead of four on macro short and split. Beyond the identity-selection cap, reads now go directly to the selection row; check long-context latency separately.
- Reducers: bounded, ordered split merge with local weights, no LDS or workgroup barrier. Macro WoA uses the short kernel's constant XOR partners; disassembly shows zero `ds_bpermute` in macro reduce. Additional standalone part-5 object included because it uses the same body.

## Offline evidence

`bash build.sh macro_chain macro_attn macro_reduce csa_splitkv_m csa_attn_m` uses wrapped TheRock hipcc `--genco --offload-arch=gfx906 -O3 -fuse-cuid=none`, then extracts the gfx906 ELF. Each object passed the requested repository strict gate with `--max-vgpr 40` plus `--abi-header` and `--kernarg-map` (required for split symbol mappings). See `gate.log`, `isa.log`. Zero spills, scratch, FLAT and 64-bit BFE. Whole-ELF `.text` sizes include alignment and companion symbols.

| Object suffix | Max VGPR | Max LDS B | .text B |
|---|---:|---:|---:|
| macro_chain | 38 | 5568 | 13928 |
| macro_attn | 40 | 10336 | 6160 |
| csa_splitkv_m | 40 | 10336 | 13376 |
| macro_reduce | 18 | 0 | 3936 |
| csa_attn_m | 40 | 10336 | 5064 |

`bash verify.sh` exports the pre-patch header from the isolated clone's HEAD and runs three standalone CPU tests with `-ffp-contract=off`. See `verify.log`:

- Differential replay: **0/18,944 BF16 mismatches** plus byte-exact split scratch. Positions 0, 29, 44, 126 (crossing), 186, 240 (indexed), 484; M=3/4/6/12, 1–4 splits. Deliberate output and partial bit flips rejected.
- Chain vs M12 projection oracle: **0/110,592 FP32 mismatches**; swapped-block control triggered 73 mismatches. Macro CPU replay including WoA passed M=2–12 with one-bit controls. Privacy audit passed.

These are CPU test vectors, not a proof of device transcendental behavior or end-to-end token parity. Before deployment compare live output tokens and per-kernel timings with the same model, M, ranks and positions, first changing attention/reduce alone, then adding chain. No speedup is claimed from instruction counts.
