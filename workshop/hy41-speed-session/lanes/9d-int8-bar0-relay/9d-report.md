# Lane 9D — INT8 BAR0 wide relay

**Offline gates: PASS. Hardware time and standalone KL: not measured.** The opt-in is `VJ_HY41_WIDE_RELAY=1 VJ_HY41_WIDE_INT8_AR=1`. Set both before building/caching plans; use the same setting on every rank. Unset, `0`, or any other INT8 value keeps the existing relay. The original duo and M12 kernel sources are unchanged. Production wide merges still require M=5..12; the wire tests also exercise M=1..4.

## Wire and memory

The original M12 sends **FP32**, not FP16: 13 checked 64-byte lines per 192 values. The new kernel sends four lines: 48 packed words, three FP32 scales, three peak indices, six padding words and four original line checks. Each group of 64 uses symmetric absmax/127, round-to-nearest-even and codes in [-127,127]. When only one lane exceeds a quarter of the maximum, its index selects full scale and the other 63 use scale/4. The plain per-64 prototype missed the outlier test (M=1 relL2 0.01223245); using spare checked words for this refinement brought the same case to 0.00601342. Nonfinite inputs are mapped to zero; zero groups use unit scale.

Both hops use the same format. The hub adds its original FP32 partial to the two decoded partials in the original order. Its mixer reproduces the rounded outgoing sum locally, so all three ranks consume identical values. Same `SiteKA`, two sender groups/two rounds, hub assignment, `site_sum_tag`, `take_lines`, `put_cell`, `take_cells`, 5,000,000-tick timeout, status word and queue barriers. No new flags, fences or host waits. Replays update only tags, not dedicated bank pointers.

| BAR0 stores, including framing | Original B | INT8 B |
|---|---:|---:|
| One wave, one destination | 832 | 256 |
| One row equivalent (16 waves; card 1 per direction) | 13,312 | 4,096 |
| All links, one row (two partials + two sums) | 53,248 | 16,384 |
| M=8, all links, 79 sites | 33,652,736 | 10,354,688 |
| M=12, all links, 79 sites | 50,479,104 | 15,532,032 |

**69.23% fewer framed bytes** (3.25× smaller; raw codes 4× smaller). These are layout counts, not PCIe measurements. The existing per-card `kRelayBytes` is still 786,432 B: two senders × two banks × 12 rows × 16,384 B pitch. **Additional relay VRAM: 0 B.** No new sync or staging allocation.

## Code object

From `source/`: `HIP_PLATFORM=amd OUT="$PWD/../build" ONLY=site4_rows64_relay_m12_int8 bash tools/hy41_ffn_build.sh kernels`. This uses the M12 TheRock 7.12 hipcc toolchain, `--genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm`, and unbundles the code object. Install alongside the existing lossless module, not instead of it. The engine enumerates `.hsaco` files; the preflight outside this lane still explicitly requires the original symbol.

- Artifact: `build/vj_hy41_site4_rows64_relay_m12_int8.hsaco`, SHA256 `2d1533d288291a1d0e4d53e48cd84b34e84d3e84164f4e26399b198d111358a8`.
- `llvm-readelf -n` and `llvm-objdump -h -d` (adjacent `.notes` and `.isa`): gfx906 wave64, 256 threads, 168-byte argument, **33 VGPR, 70 SGPR, 11,452 B LDS, 11,248 B .text**, zero VGPR/SGPR spills, zero private segment, no dynamic stack. LDS uses the permitted 12,288 B limit, not the preferred 4,096 B. The mixer transposes eight terms per team at a time to preserve the FP32 reduction order at low register count.
- `tools/hy41_hazard_check.py`: PASS, 2,148 instructions, zero flagged sites. Independent ROCm 6.4.1 build: 34 VGPR, 72 SGPR, 11,452 B LDS, 11,288 B .text, zero scratch/spills, hazard PASS.

## CPU verification

`g++ -std=c++20 -O2 -ffp-contract=off -DHY41_EMU -Wno-attributes -fsanitize=address,undefined -fno-sanitize-recover=all -I. -Iinclude tests/test_hy41_relay_m12_int8.cpp -o ../build/test_int8` then `../build/test_int8`: **PASS**, no sanitizer diagnostics (`build/asan.log`). 479,232 unique output positions, three ranks checked, 24 M/bank combinations, outliers, zero rows, negative and mixed magnitudes. Worst per-case FP32 relL2 0.006322826361. Bias is signed mean of decoded minus reference.

| Reference | relL2 | max absolute error | bias |
|---|---:|---:|---:|
| Ordered FP32 sum | 0.005941871923 | 0.1333932877 | -3.285265398e-06 |
| Same sum rounded to FP16 | 0.005943885546 | 0.1329050064 | -3.515324585e-06 |

The test compares every inbox byte with an independent encoder, including unused regions; checks stale tags, prior failure, torn scale and peak metadata, and exact dispatch flags. It runs the fused mixer on all ranks for one M=12 row using independently preseeded inter-group cells (the emulator runs groups serially), checking all group cells, streams, post and output. `HY41_RELAY_M12=1 test_relay_wait 33 70 11452` passed the existing wait model including 400 M12 launches and lost-card cuts (300 modeled slots versus 120 required). The existing wide-step suite passed with INT8 off and again with INT8 on using only a compile-stream substitution of the three expected kernel strings; no edits to that test. This covers guard checks and warm replay (`build/wide-{off,on}.log`).

`9d.patch` was made with `git add -N` and `git diff` against a lane-local index of the original scoped files, avoiding writes to the shared worktree index. `git diff --check`, forward cached apply check and reverse apply check passed.

**Still unverified:** MI50 execution, BAR0 ordering and latency on silicon, C=2/C=3 whole-step savings and standalone KL ≤ 0.003 versus Wave 1. Synthetic relL2 is not a KL measurement. No GPU or queue operations were run.
