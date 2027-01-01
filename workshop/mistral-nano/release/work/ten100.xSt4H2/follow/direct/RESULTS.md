# Direct: two K blocks per scalar line (offline only)

**Screen `v0.hsaco` first**, then `v1.hsaco` against `ax1/v017.hsaco` at M20. Both use `direct.hip`, ROWS=5 SPLIT_K=4 RB=8 COLS=1 GENERIC=0. Only new knob: `SCALE_HEAD=0` rolls the scale pair with the activation line; `1` front-loads all five scale pairs. PIPE and LOCK no longer apply. For other shapes keep the incumbent R and split; do not change the reduction tree. No GPU timing, token check or hardware approval claimed.

## What changes

Instead of optimizing a single 32-byte activation fetch, process consecutive blocks **as two independent integer dot chains**. One aligned scalar x16 fetch feeds both chains, and one x2 fetch supplies their two FP32 scales. The four weight x4 loads and two ushort loads keep the original N32 addresses. The first two dots consume the current line before LLVM issues the next line, so the subsequent 14 dots and six conversion/multiply/FMA operations can overlap the next scalar fetch. Scheduler barriers are compiler intrinsics, not workgroup synchronization; no manual waits or inline loads. The live activation window rotates between two SGPR ranges. No LDS staging, new dispatch or format change.

K=3072 gives 96 blocks; splits 4/8 give even runs of 24/12. Row stride 3456 is 54 lines. For even u the paired read is at `u*32` and scales at `3072+u*4`, ending no later than bytes 3071 and 3455 respectively. Requires the specified full alignment, M>R, R=4/5/6. Signed dot partials are bounded by 524288. Each block keeps its own conversion and rounded `dw*xs` then serial FP32 FMA, even before odd. Gate/router and final stores/collapse source compared identical to `../../axis.hip`. The grid and 640-byte argument ABI are unchanged.

## Static screen, gfx906

| tile2d | VGPR | SGPR | kernel B | ELF .text B | scratch / SGPR spills / VGPR spills | MUL32 | strict |
|---|---:|---:|---:|---:|---|---:|---|
| v017 baseline |39|80|4752|5264|0 scratch|0|PASS|
| v0 |39|70|5192|5776|0 / 0 / 0|0|PASS|
| v1 |39|76|5192|5776|0 / 0 / 0|0|PASS|

Both candidates: tile2d LDS 8192 B (existing router), collapse 7 VGPR / 18 SGPR / 400 B / no spills. No flat instructions. Files `base.gate`, `v0.gate`, `v1.gate`, `metadata.txt`, `*.dis`, `SHA256SUMS`.

Normalized to 64 K per wave, `base.dis:130-217` twice vs `v{0,1}.dis:138-281` once:

| issued instructions | baseline | direct |
|---|---:|---:|
| scalar loads |20|10|
| scalar address/control incl. branch |28|9|
| nop |4|0|
| waits |6|7|
| vector loads |6|6|
| VALU incl. 80 dot4 |112|112|
| total |176|144|

This cuts instructions by 18.2%, **not** a speed estimate. No reduction in payload bytes or mandatory VALU. No occupancy increase assumed. Main risk: five LGKM waits instead of two per pair, although four have 20 intervening VALU instructions after the last scalar issue. VM waits decrease from six to two (baseline combines two with LGKM); the new loop drains VM before starting arithmetic. v1 removes a scale issue from each rolling stage at higher SGPR cost. An early generic-vector trial generated flat loads and was discarded; final native address-space-4 vectors are scalar loads in both objects.

## CPU differential

Run `OPENBLAS_NUM_THREADS=1 python3 -B cpu_test.py` here; output `cpu.log`. PASS **72,960 bitwise FP32 accumulator comparisons** across the original v017 disassembly and both candidate disassemblies, each against independent natural-layout int32 einsum plus libm `fmaf`. Synthetic signed int8 data including extrema, signed zeros and small half scales. M=8,10,20,23,30; one full 64-lane wave tile at a different column offset per M (including both ends of N=6912), every row group and all four splits. The restricted interpreter injects geometry and pointer values at the dense preheader, executes actual disassembled loop operands, address increments, waits/read-dependency checks and branches, and reads the registers selected by split stores. Not an execution of dispatch, stores, router, gate or collapse; not a timing or hardware hazard simulator. Separate geometry check covers M=8..30, R=4/5/6, S=4/8, all 108 column tiles, ordered pair bounds and unique tail ownership. Only R5/S4 compiled and ISA-replayed.

## Reproduction (one value of H at a time)

Headers under `inc/` are local copies of the transitive project includes. `base.dis` is `../../axv17.dis`. Commands mirror taxis0 and spcheck, not the autotuner. TheRock supplies hipcc, bundler and objdump; its installation lacks llvm-readelf so the strict gate uses its `/opt/rocm` fallback for ELF metadata only.

```sh
export TMPDIR="$PWD" HIP_PLATFORM=amd VEGAJET_ROCM_PATH=/srv/dev/opt/therock-7.12
T=$VEGAJET_ROCM_PATH/lib/llvm/bin
H=0  # or 1
$VEGAJET_ROCM_PATH/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -iquoteinc -DUP=1 -DM5N_LONG_SWARM -DM5N_PACKED -DROWS=5 -DSPLIT_K=4 -DRB=8 -DCOLS=1 -DGENERIC=0 -DSCALE_HEAD=$H direct.hip -o v$H.bundle
$T/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=v$H.bundle --output=v$H.hsaco --unbundle
$T/llvm-objdump -d --mcpu=gfx906 v$H.hsaco > v$H.dis
python3 -B ../../../../src/tools/vj_strict_gate.py --max-vgpr 48 --src direct.hip --kernarg-map spartabi v$H.hsaco > v$H.gate
```
