# Phase 2A — independent HY4.1 attention (CPU-only)

**PASS: nine gfx906 resource gates, CPU byte parity, bounds replay, C++20 compile/link.** No device execution or timing. Baseline `source` commit `d8e1308`. Enable with `VJ_HY41_INDEP_ATTN=1`; default off.

## Integration

- `2a-attn-qk.patch` is `git -C source diff` with intent-to-add for the two new files. It changes only `core/hy41_indep_attn.hpp`, `ops/kernels/vj_hy41_indep_attn.hip`, `core/hy41_rows_step.hpp`, and the `merge_opts` line in `tools/hy41_engine_rows.inc`. `git diff --check` and reverse-apply check passed. No far or native serving changes.
- **Runtime registration required:** `core/kfd_runtime.cpp` rejects unlisted symbols even when the object passes the resource gate. The shared `ops/kernels/hsaco_gates.txt` was outside the assigned files. `build/manifest.patch` supplies the nine `stream` entries separately (apply-check passed); include these in the integration manifest and regenerate `hsaco_gates.inc` before rebuilding `hsaco_gate.o`. The lane's `build/hy41_flash` already links a local gate object generated from the augmented manifest using the project's CMake rules. No gate waiver. `build/SHA256SUMS` is the single line to add to the decode module directory's manifest alongside `build/vj_hy41_indep_attn.hsaco`; do not replace the other module entries.
- `build/engine.o` and `build/hy41_flash` built with g++ C++20, `-O1 -DHY41_WITH_PROMPT`, the Phase 0 prompt object and the existing tag-host-a1 common objects except for the rebuilt gate. The engine was linked, not launched.

## Implementation and constraints

`RmQkKA` is 128 bytes; `RmQkIndepKA` is 176. It contains the base plus four exact cache addresses and positions from the already-patched scalar launches. The KV group calls `lin_row` on the reconstructed row. Q/K uses the existing Q8S record pipeline, refilling q_b then k_b once across all K activations. It requires the engine's contiguous `kLinQd` stride. Here `split=0`, including K=4: the original overflow split into two K=2 products rereads those weight pairs. The KV groups start at `4*nh`.

`RmCoreIndepKA` is 256 bytes. It retains even inactive store metadata for byte-exact replay, with checked 64-byte strides and per-row deltas for raw/keys/screen. A workgroup covers two different gate tiles with `rows64k<K>` (not RMC's sparse K=3/4 half-row split that rereads weights). Core groups concatenate the exact per-row grids from `rm_plan`; neither the starting position nor the reduction shape is borrowed from another slot. Window uses the actual `hy41_layout.hpp` constants: **512 tokens, 1,024 ring slots**, not 4,096. Sparse uses the scalar stage position for Q/K and `near_pos` for the gathered region.

The original `core_sparse_512<1>` needs **18,432 B** LDS and cannot be called unchanged under the 12,288 B limit. The new core retains its eight heads/group and 16-position arithmetic. It stages dimensions 0–2 then 3–8, computes values 3–7, and restages 0–2 for those values. This loads 12 rather than 9 planes per group but preserves the order of every dot, value sum and final reduction. Inactive waves still copy and synchronize. The legacy multi-row window core also assumes a shared ring and does not specialize K=1 for eight heads.

Only independent native K=2..4 `lin_qk` / `lin_beside` sites that round-trip exactly can merge. One barrier remains per merged site. Active index stores, selection pointers, unsupported layouts and other kernel names stay scalar. `--striped-raw` requires scalar mutable sites for its separate bounds/router proof in `stripe_roles.inc`; the one engine include change communicates that restriction. Other arms are unaffected.

## gfx906 code object

Compiled using the requested command (see `build/genco.sh`):

```sh
hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm -Isource -Isource/include source/ops/kernels/vj_hy41_indep_attn.hip -o build/vj_hy41_indep_attn.hsaco
```

This hipcc emits a Clang offload bundle. `clang-offload-bundler` extracted its `hipv4-amdgcn-amd-amdhsa--gfx906` ELF to the requested `.hsaco` path. `build/hipcc.log` contains three nonfatal loop-unroll remarks for the Q/K entries. `llvm-objdump --arch-name=amdgcn --mcpu=gfx906 --disassemble --headers` output: `build/isa.txt`. `llvm-readelf -n` and `-s`: `build/metadata.txt`, `build/symbols.txt`. Text is the individual ELF FUNC symbol size in bytes, not total section size.

| Symbol | VGPR | SGPR | LDS B | .text B | Private B | SGPR spills | VGPR spills |
|---|---:|---:|---:|---:|---:|---:|---:|
| `vj_hy41_rmpi_sp_k2` | 37 | 88 | 12288 | 10188 | 0 | 0 | 0 |
| `vj_hy41_rmpi_sp_k3` | 37 | 72 | 12288 | 11104 | 0 | 0 | 0 |
| `vj_hy41_rmpi_sp_k4` | 37 | 96 | 12288 | 11776 | 0 | 0 | 0 |
| `vj_hy41_rmpi_win_k2` | 40 | 88 | 12288 | 11008 | 0 | 0 | 0 |
| `vj_hy41_rmpi_win_k3` | 40 | 72 | 12288 | 11924 | 0 | 0 | 0 |
| `vj_hy41_rmpi_win_k4` | 40 | 96 | 12288 | 12596 | 0 | 0 | 0 |
| `vj_hy41_rmqi_k2` | 32 | 53 | 4608 | 6636 | 0 | 0 | 0 |
| `vj_hy41_rmqi_k3` | 36 | 71 | 6912 | 7776 | 0 | 0 | 0 |
| `vj_hy41_rmqi_k4` | 40 | 87 | 9216 | 8904 | 0 | 0 | 0 |

`build/verify.py` asserts the symbol set, coefficients above against limits, ABI sizes and zero spills. `source/tools/vj_strict_gate.py --max-vgpr 40` passed all nine (`build/gate.log`); `build/runtime_gate` also passed all nine against the compiled manifest, zero waivers (`build/engine.log`). ELF SHA-256: `6a9c3dc76d1ad246a53fe73bde845faaa808cae9cf5bb7a7240cd7e17e5dc0c0`.

## CPU correctness

- `bash build/emu.sh` builds and runs `build/test_indep_attn` with `-DHY41_EMU -DHY41_EMU_THREADS=6 -ffp-contract=off`. The reference TU `build/serial.cpp` compiles the original `vj_hy41_lin_qk` and `vj_hy41_lin_beside` entry points unchanged. `build/emu.log`: **9/9 cases PASS**, all nine symbols exercised. The test compares whole buffers including untouched regions and sentinels by `memcmp`: KV cache, all partial query and rotary words, optional QR, partial sums, latent, gate and reset counters. **Zero differing bits** in CPU emulation; not evidence of hardware parity.
- For each K=2,3,4 the test uses the first K positions in each list: `[4096,3071,513,65538]` window; `[4096,3071,65537,4094]` sparse (phases 0,3,1,2); `[0,511,256,1024]` mixed short/ring window with odd gate tail. Heads 10/11 and 21/22. Private caches are in nonmonotone order with unequal gaps. The test checks `rows_has_one` / `rows_attn_row`, passes every reconstructed row through the actual `SynthGuard::dispatch`, and verifies rejection of foreign pointers, bad grids, argument sizes, row counts and active stores. Switch-off and striped fallback passed.
- `bash build/plan.sh`: synthetic all-layer planner using the live arm's base switches, native layouts, `far::patch` and `apply_launch_patch`. Each of three ranks at each K produced **42 Q/K, 30 window, 12 sparse** merged sites with byte-identical scalar inverses (`build/full_arm.log`). Regression tests `test_hy41_rmp_plan` and `test_hy41_rows_step` passed from `source/` (162 row argument checks, 460,944 address words, 0 bad; `build/regressions.log`).

## Expected savings, not a benchmark

At C=4 with all sites eligible, the two families go from **336 to 84 launches per rank**, removing 252 serial launches and their barriers. Logical q_b, k_b and gate weight reads drop 75%. With full gates, one copy is `(30*64 + 12*32) * (64 + 24 + 192) * 4352` = 2.808 GB across TP3; avoiding three copies saves **8.423 GB of logical weight requests**. That is about **3.34 ms of bandwidth-equivalent work** at the project's 2.52 TB/s aggregate reference if every avoided read would have hit HBM, not an end-to-end forecast. Cache hits, unchanged arithmetic, unequal occupancy, KV restaging and synchronization affect realized savings. For scale, the supplied 8.587 ms of 24.76 ms would save 6.44 ms under ideal fourfold scaling of both families; that optimistic scenario is not a measured result. Hardware time and bit parity remain unverified by design.
