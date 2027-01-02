# Phase 6B-2 — `DownList12` MoE consumers

Base: `4308dcd338c360f46cf2c1ed46fa2ca5f349d763`. CPU-only, offline gfx906 compilation and HY41_EMU; no GPU access, hardware timing, or cache-hit claims.

## Deliverables

- `6b2-moe-consumers-m12.patch`: seven new files only (two kernels, two ABI headers, shared route iterator, CPU test and old-down adapter). Neither legacy consumer nor any other tracked file was modified.
- `build/manifest.patch`: nine unwaived `stream` entries for `ops/kernels/hsaco_gates.txt`, checked separately. For integration apply both patches to the base checkout. No runtime dispatch changes.
- `build/vj_hy41_{gu_s64,down_rt}_m12_*.hsaco`: nine single-entry objects, with `.elf` (readelf notes/sections), `.isa` (objdump), `SHA256SUMS`, `kernargs` and gate logs in `build/`.

## Launch and memory contract

The packet layouts are unchanged, but ABI tags, list type and scratch strides differ. Use `GuS64M12KA` / `kGuS64M12Abi` and `DownRtM12KA` / `kDownRtM12Abi`. Pass a validated producer `DownList12` with matching `rows=M` and expert IDs in the packed weight allocation. The iterator consumes up to four set bits at a time; it uses the full byte `16*r + slot[r]` including 191. No dependence on unused entries or on equal-P expert ordering.

- GU: `gu_s64_m12_grid(M) = 48*16*M` groups of 128, one per potential expert/tile/superblock. Inactive groups return before either barrier. Uses the @once decoder, with four-bit row selection and the same mixed-format 3-in-4 register tile (only three stores). All passes publish before the six-way election. The winner adds superblocks 0..5 in order, then performs SwiGLU, optional plain output and split2/boost. `part` is `6*16*M*1024` floats. `sync` is **17 words per slot** (13,056 bytes max, global not LDS); interleaving keeps old nibble data out of counter locations when M changes. Zero once before first use.
- Between launches: `x` is `16*M*512` packed u32 words. `boost` occupies `16*M` four-byte elements, **bit masks, not numerically converted floats**, as required by the original consumer. `wt` is FP32. Maximum X/boost sizes are 393,216/768 bytes.
- Down: 60 groups of 768. Each wave computes one 256-column block for 64 output lanes at a time. Same packed weights as @downrt, audited scalar activation banks s36..99, binary FP32 tree and final four-term slot sums. `part` is `24*16*M*2*64` floats. `done` is 1,536 bytes, 64-byte aligned, zero once. One arrival per expert/tile/block after **all** row passes. `out` has 1,536 floats per row at `y_step` spacing. Counters reset on completion; do not share scratch between concurrent launches.

Both consumers decode once per **up-to-four served rows**: one pass for P=1..4, two for 5..8, three for 9..12. The same group/wave immediately revisits its tile for subsequent passes. This is not a single physical decode for P>4; cache reuse is hardware-dependent.

## gfx906 checks

ROCm 6.4.1 AMD clang 19, HIP C++20, `-O3 -ffp-contract=off -mllvm -structurizecfg-skip-uniform-regions`. Each row below passed `tools/vj_strict_gate.py --max-vgpr 40 --max-lds 12288` with explicit 96/72-byte ABI map, `--require-abi-set`, source scan, `vj_isa_scan`, and `vj_hsaco_gate` built using the separately patched manifest. **Zero private bytes, zero VGPR and SGPR spills, zero waivers on all nine.**

| Kernel suffix | VGPR | SGPR | LDS bytes | .text bytes |
|---|---:|---:|---:|---:|
| gu_s64_m12_16 | 33 | 91 | 4096 | 17140 |
| gu_s64_m12_18 | 35 | 91 | 2048 | 17868 |
| gu_s64_m12_21 | 38 | 95 | 4096 | 17928 |
| gu_s64_m12_22 | 36 | 92 | 2752 | 18168 |
| gu_s64_m12_22_18 | 36 | 89 | 4800 | 19172 |
| gu_s64_m12_23 | 40 | 92 | 1024 | 17684 |
| down_rt_m12_18 | 35 | 104 | 2048 | 10300 |
| down_rt_m12_21 | 38 | 104 | 4096 | 10400 |
| down_rt_m12_23 | 37 | 104 | 1024 | 9684 |

`build/strict.log` includes the mandatory hidden-register CFG checks for all three down variants. `build/hazard.log` and `build/barrier.log`: 9/9 passed. The IQ3 sign inserts drain shared scalar/LDS lgkmcnt before use. `build/fp.log`: same FP mode and no additional rounding instruction kinds vs separately compiled original `gu_s64_rows` and `down_rt` references (9/9). This checks instruction families, not numerical equivalence by itself.

## CPU parity — PASS

48/48 HY41_EMU cases passed, **254,089,728 bytes compared, 0 differing bits**. Six (gate/up → down) pairings: 16/16 → 18, 18/18 → 18, 21/21 → 21, 22/22 → 23, 22/18 → 21, 23/23 → 23. Each pairing ran mixed routes for M=6,8,9,12 (D=51,72,84,126; every P from 1 through M), plus M=12 with all-distinct routes (D=192) and all-shared routes (D=16, all P=12), and M=1,4. The tests shuffle slot positions and reuse sync/done across shapes.

The reference partitions each batch into groups of four plus individual remaining rows. `gu_s64_rows.hip` runs directly; `tests/hy41_m12_down_ref.py` adapts the original `down_rt.hip` for CPU because it has no emulation branch. It replaces the device interface and ISA-only operations, including the hidden banks with per-fiber pointers and dot2 with the repository's emulator. Original reference decoding, task traversal and reductions remain in use. `memcmp` covers GU partials, plain SwiGLU, split2 X, boost words, down partials and final FP32 rows including sentinel padding (`u_step=1553`, `y_step=1567`). Tests also check finite outputs, both boost decisions and counter resets. These are source-level emulation results, not native execution or proof of GPU timing, cache behavior or instruction-internal rounding.

## Reproduction from the lane directory

```sh
for f in 16 18 21 22 22_18 23; do bash build/compile.sh gu_s64 "$f"; done
for f in 18 21 23; do bash build/compile.sh down_rt "$f"; done
bash build/gate.sh
bash build/fp.sh
bash build/emu.sh
```

The scripts operate against `source/` with the manifest **not** applied there. `gate.sh` generates the manifest include under `build/`. `emu.sh` builds six C++20 executables with GCC 13.3 and `-ffp-contract=off`, and writes one `build/emu_*.log` per pairing.
