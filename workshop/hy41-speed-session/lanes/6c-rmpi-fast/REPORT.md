# Phase 6C — independent attention, gfx906, CPU only

**All nine symbols passed the strict gate and Lane 2A byte comparisons.** The six RMPI kernels now fetch nine KV planes instead of twelve and execute two fewer workgroup barriers per 16 positions. No hardware run or speed claim. **Tradeoff:** the two score passes read the query twice; total logical load bytes increase for full groups. This is a KV-traffic improvement, not evidence that the measured 3.225 ms has fallen.

Base: `4308dcd338c360f46cf2c1ed46fa2ca5f349d763`. `6c-rmpi-fast.patch` is exactly `git -C source diff`; the only changed repository file is `ops/kernels/vj_hy41_indep_attn.hip`. `git diff --check` and reverse apply-check passed. The ABI, gate-tile arithmetic and RMQI sources are unchanged.

## Tile and arithmetic

`lin_beside` computes a single 16-position maximum before updating values. Two eight-position online softmax updates would not preserve rounding. The implementation splits **scoring only**, at 10+6 positions. This leaves just six live dot accumulators during the high-pressure second pass. A tested 8+8 version needed two separate four-position dot passes on the second half and read Q three times; it is not the patch.

* A row of LDS is 64 packed FP16 pairs (256 B). The first copy uses rows 0–35 for positions 0–7 and 47 down to 39 for 8–9. The producers read the entire 8–11 pool once, carrying 10–11 in registers until the second copy. No head has to reload that pool. The first ten reduced scores go to scalar registers.
* Keep rows 0–15 and 43–47 in LDS. Save rows 16–31 and 42–40 in 19 packed VGPR words per lane. Rows 32–35 and 39 were RoPE, no longer needed. Reuse 16–33 for positions 12–15 and 34–42 for the carried 10–11. The highest row is 47, hence 12,288 B. Inactive heads still do their assigned copies and workgroup barriers.
* Each score uses dimensions 0–8 in order, and the same three-term Q addition. `gather_pool` specializes `gather16`: the selected half of each mirror gets the matching operand from the opposite lane. The sum tree is still XOR 15, 7, 2, 1, 16, 32. The 16 scores are assembled before masking, `wmax`, exponentiation and the original normalization update. Independent output dimensions can retire in a different order, but each still scales the previous sum once and folds positions 0–15 in order with FP32 `fmaf`. The partial-row reduction remains in its original order.

## gfx906 results

Before → after, one number if unchanged. `.text` is each ELF FUNC size in bytes. Counts are **static instructions** with the named mnemonic prefix inside the symbol's address range, including the gate and finish branches. `build/compare.py` checks the nine symbols, ABI sizes, spills, resources and barrier counts and writes per-opcode histograms.

| Symbol | VGPR | SGPR | LDS B | .text B | global_load | buffer_load | ds_read | ds_write | s_barrier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vj_hy41_rmpi_sp_k2` | 37→40 | 88→92 | 12288 | 10188→10712 | 11 | 42→31 | 56→48 | 8→15 | 9→7 |
| `vj_hy41_rmpi_sp_k3` | 37→40 | 72→92 | 12288 | 11104→11628 | 11 | 42→31 | 56→48 | 9→16 | 9→7 |
| `vj_hy41_rmpi_sp_k4` | 37→40 | 96→97 | 12288 | 11776→12300 | 11 | 42→31 | 56→48 | 9→16 | 9→7 |
| `vj_hy41_rmpi_win_k2` | 40 | 88→95 | 12288 | 11008→11508 | 11 | 69→58 | 56→48 | 9→15 | 9→7 |
| `vj_hy41_rmpi_win_k3` | 40 | 72→95 | 12288 | 11924→12424 | 11 | 69→58 | 56→48 | 10→16 | 9→7 |
| `vj_hy41_rmpi_win_k4` | 40 | 96→97 | 12288 | 12596→13096 | 11 | 69→58 | 56→48 | 10→16 | 9→7 |
| `vj_hy41_rmqi_k2` | 32 | 53 | 4608 | 6636 | 23 | 0 | 38 | 3 | 3 |
| `vj_hy41_rmqi_k3` | 36 | 71 | 6912 | 7776 | 23 | 0 | 54 | 4 | 3 |
| `vj_hy41_rmqi_k4` | 40 | 87 | 9216 | 8904 | 23 | 0 | 70 | 4 | 3 |

**All nine, both builds:** 0 private bytes, 0 VGPR spills, 0 SGPR spills, wave64, 0 `s_bfe_i64`. Kernarg sizes: 256 B RMPI, 176 B RMQI. RMPI theoretical occupancy is unchanged: both 37 and 40 allocate 40 VGPRs, giving six waves/SIMD (`floor(256/40)`), 24 waves/CU or three 512-thread groups (60% of 40 waves). Even 97 SGPRs rounded to 112 permit seven waves/SIMD; 12 KiB LDS permits five groups. These are resource limits, not achieved occupancy.

## Dynamic work per 16 positions, derived from disassembly and wave predicates

The KV path uses **buffer** loads, not `global_load_*`. Static KV sites remain nine `buffer_load_dwordx2` (sparse) or 36 `buffer_load_ushort` (window). Previously the three copies ran on 4+8+4 waves. Now six waves copy the first two pools, three copy the split pool and three copy the last pool. Wave 5 handles two assignments. Every assignment loads three planes of four positions for 64 lanes. Hence sparse executes 48→36 wave loads, window 192→144; both request **24,576→18,432 KV bytes** per workgroup, a 25% reduction from baseline. The new pair layout uses narrower LDS writes, so more static `ds_write` sites do not mean more bytes. The old loop had six barriers, now four, with the inter-block one skipped on the first iteration in both: `6B−1` → `4B−1` for B blocks. The other three static sites are one gate barrier and two multi-row finish barriers.

The Q path now loops, so fewer static `buffer_load` sites do **not** imply fewer dynamic loads overall. Each active head reads 25→50 FP32 words per lane per block (8×3 partials plus RoPE, twice). At eight active heads that is 51,200→102,400 Q bytes. Combined logical Q+KV bytes are 75,776→120,832. The second Q pass revisits the same addresses; cache hits, HBM traffic, stalls and net speed are unknown. Measure before promoting.

## Verification and artifacts

From the lane directory, `bash build/genco.sh` ran the following before and after the edit, then unbundled the gfx906 ELF from hipcc's Clang bundle using `clang-offload-bundler`:

```sh
hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm -Isource -Isource/include source/ops/kernels/vj_hy41_indep_attn.hip -o build/vj_hy41_indep_attn.hsaco
python3 -B source/tools/vj_strict_gate.py --max-vgpr 40 --src source/ops/kernels/vj_hy41_indep_attn.hip build/vj_hy41_indep_attn.hsaco
python3 -B build/verify.py
python3 -B build/compare.py
bash build/emu.sh
```

* `build/before/` and `build/`: `isa.txt` (`llvm-objdump --arch-name=amdgcn --mcpu=gfx906 --disassemble --headers`), `metadata.txt` and `symbols.txt` (`llvm-readelf -n` and `-s`), `gate.log`, `hipcc.log` and the ELF. Three nonfatal RMQI loop-unroll warnings. Final source-scan gate `build/gate-src.log`: **9/9 PASS**. ELF SHA-256 `fa22bfb8e80f2ff106d1ff8a38b896e695cff9ec7938247983a367a59ce71726`.
* `build/emu.log`: **9/9 cases PASS, zero differing bits**, plus switch-off. Recompiled the unchanged Lane 2A `test_indep_attn.cpp` and `serial.cpp` using C++20, `-DHY41_EMU -DHY41_EMU_THREADS=6 -ffp-contract=off`. For K=2,3,4 the original `vj_hy41_lin_qk` and `vj_hy41_lin_beside` were compared against the independent symbols for window, sparse and short-window/odd-gate cases. Full cache, part, QR, tmp, latent, gate and done buffers including sentinels matched by `memcmp`; reset, ABI and SynthGuard checks passed.
* `build/tails.cpp` / `build/tails.log`: **64/64** additional single-row direct core comparisons against `lin_beside`, all lengths 1–32, 1–8 heads, sparse and wrapped window, `memcmp=0`.
* Separate release check `bash tools/privacy_audit.sh`: **FAIL** on pre-existing working-tree matches such as `core/ds41_iq1m_loader.cpp:172` (`s.gguf` also present in HEAD); history skipped because the audit baseline is absent from this clone. Neither the HEAD nor patched kernel matches the audit patterns. `build/privacy.log` retained; no unrelated edits.
