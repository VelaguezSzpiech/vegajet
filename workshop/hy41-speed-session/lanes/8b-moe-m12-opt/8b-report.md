# Lane 8B — HY4.1 m12 MoE, offline gfx906 audit

Base: `source` at `6b8842ad97c279f01aeef68997056871dd86b073`. Patch: `8b.patch`. The **nine candidate ELFs are directly under `build/`**; `build/before/` contains the unmodified controls. Do not mix the directories. No GPU execution, hardware counters, timing result, or deployment. The p7win 9.619 / 12.294 ms figures are the supplied starting point, not measured here.

## What changed

- **Both:** the original four `global_load_ubyte` instructions in `m12_take4` fetched the same slot four times on singleton experts. The common path now reads a single aligned word with SMEM; larger masks use three contiguous slot words (typically an `s_load_dwordx2` plus `s_load_dword`). GU's winner uses a scalar slot load too. Packed positions, low-nibble masks, padding, pass order and the list layout are unchanged.
- **GU:** pipeline IQ2_S first-level LDS indices for group g+1 under the second half of group g, including the gate side of `22_18`. Example in `build/vj_hy41_gu_s64_m12_22.isa`: lines 2265–2268 issue `ds_read_u16`; the drain and dictionary reads are at 2310–2318. The baseline at 2307–2319 issued the drain immediately after the four reads. This trades 2–3 VGPRs and earlier weight consumption for independent work between the dependent reads. The boost winner reads the same eight contiguous nibbles via two GLC `buffer_load_dwordx4` rather than eight scalar-width buffer instructions. Raw buffer addressing avoids assuming 16-byte alignment of a 17-word-stride slot. Same bytes, fewer instructions.
- **Down:** fetch both halves and signs as one group, queue the next group before decoding the current one and guard the final iteration. For one/two served rows, fill the spare reserved scalar banks with the odd term at `off+64`, issue both halves' LDS lookups and drain the activation batch before using it. Three/four-row passes reuse those banks only after the even term. IQ3_S P=4 rematerializes the lane ID to avoid a spill seen in an intermediate build. `build/audit.py` checks the emitted s36–99 references, loads, full waits before first dot, bank sequence, and 16 distinct operands per bank. CPU emulation also follows the new bank assignments. The last arriving wave's 32 partial loads now issue before the first VMEM wait (previously four at a time); no change to reduction order, atomics or publication fences. Example: down 21 lines 154–200 vs control 151–163.

## Before → after ISA

Single values are unchanged. Sizes in bytes; counts are static across the entire object, **not** per-token traffic or measured stalls. `slot` = global byte loads. `DS` = LDS read instructions, `fill` = global dwordx4 table-copy instructions. `waves` is a resource ceiling per CU, not achieved occupancy.

|Kernel|VGPR|SGPR|LDS|.text|s_barrier|s_waitcnt|slot|DS|fill|waves|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|GU 16|31|93→91|4096|17336→17364|2|133→125|5→0|48|2|32|
|GU 18|33|93→91|2048|18068→18096|2|131→123|5→0|96|1|28|
|GU 21|36|97→95|4096|18128→18156|2|127→119|5→0|96|2|28|
|GU 22|34→36|94→92|2752|18388→18404|2|139→134|5→0|144|2|28|
|GU 22_18|34→37|87→85|4800|19352→19368|2|136→134|5→0|120|3|24|
|GU 23|38|94→92|1024|17844→17872|2|159→151|5→0|192|1|24|
|Down 18|32→38|104|2048|10424→10456|1|111→77|4→0|32|1|24|
|Down 21|35→40|104|4096|10536→10616|1|115→82|4→0|32|1|24|
|Down 23|34→38|104|1024|9800→9980|1|111→98|4→0|64|1|24|

**All nine:** zero VGPR spills, SGPR spills and private/scratch bytes; no LDS-direct loads, flat loads or unknown opcodes. Each meets ≤40 VGPR, ≤12288 B LDS, <24576 B `.text` (not whole ELF size). Symbols match `ops/kernels/hsaco_gates.txt`; both ABI headers unchanged. Wave64, by-value arguments 96/72 bytes, 8-byte alignment, 128/768 work items for GU/down. There are no down 16 or 22 kernels in this ABI. The occupancy estimate in `build/audit.py` rounds VGPR/SGPR/LDS to 4/16/512 units; it limits whole groups by per-SIMD registers, 64 KiB LDS and 16 groups/CU. It does not account for launch size or divergent work.

## Memory and bank findings

|Question|Control|Candidate|
|---|---|---|
|Fixed inter-lane stride of 32 dwords or a multiple|None found|None introduced|
|Global/constant grid gathers inside K loop|0|0|
|Data-dependent LDS conflicts|Possible|Still possible, not measured|
|Down final reduction dword loads before first VMEM wait|4|32|
|GU boost winner GLC loads|8 × 32-bit|2 × 128-bit|

Both kernels already stage their full expanded codebooks once per active group with `global_load_dwordx4` → `ds_write_b128` followed by a group barrier. The sole shared storage is the aligned flat table (`Shared::tab` / `m.w`); neither private reduction arrays nor split activations are shared matrices. Consecutive staging lanes write four consecutive dwords each, so eight consecutive lanes cover 32 banks. A constant table-base offset is not a stride between lanes. With bank = `(byte_address >> 2) & 31`, IQ4_XS uses bank `idx mod 32`, IQ3 uses bank pairs starting at `2*idx mod 32`; IQ2_XXS uses two 64-bit planes 2048 bytes apart (`ds_read2st64_b64`), and IQ2_S accesses a packed u16 ID table then a u64 dictionary. In mixed GU the second table starts 2752 bytes after the first. These are code-dependent gathers: equal addresses can broadcast, distinct addresses sharing banks can serialize. Adding a constant pad to either plane only rotates banks and cannot fix intra-plane collisions. No speculative padding, table replication or fabricated bank-conflict savings.

Weight planes are SoA: adjacent lanes already read adjacent 16- or 32-bit elements via GU MUBUF or down GLOBAL. The next dword plane is 256 bytes away for that lane; a per-lane uint4 there would fetch neighbors, not four coefficients of that output. Down's extra static load sites are the prefetch prologue; runtime still reads eight groups, no ninth group. GU activations are already wave-uniform `s_load_dwordx16` (IQ4_XS: two x8 slices); down uses x16. The two GU waves still load the same row input separately. Mixed GU still pads P=3 to P=4. Repeated passes for >4 rows still re-read the pack. No claim of reduced L2 bytes or cache misses. GU's second barrier joins the two producer waves before the completion atomic; down's only barrier protects table staging. `BAR()` is a compiler scheduling boundary, not `s_barrier`.

## Grid and tail audit

For D distinct routed experts, GU launches `768*M` groups, of which `48*D` work and the rest return before staging. At M=8/12 that's 6144/9216 launched (remainders 24/36 modulo 60); active groups are divisible by 60 only when D is a multiple of 5. Even the minimum 16 experts yields 768 active groups. Down launches 60 groups of 12 waves, enough for nominally one group per CU, **not** the two groups/CU allowed by the resource ceiling. Each wave handles `floor(D/15)` or `ceil(D/15)` tasks. A full last round requires D divisible by 15. Example D=113/155: 7–8 / 10–11 tasks per wave. Row count per expert, extra passes, and only 24 tile winners doing the final reduction can create tails even with divisible counts. No scheduling or zero-tail guarantee. Grids were not changed because callers and span checks enforce them.

## Reproduction and evidence

From the lane root, `python3 -B build/compile.py .` builds the current source, and `python3 -B build/audit.py` re-disassembles, compares the saved controls and emits checksums. The control was compiled identically before edits. ROCm 6.4.1 clang 19 via `hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm -std=c++20`; per-object commands in `build/*.log`. This hipcc emits a Clang bundle; the script selects the single gfx906 ELF using bundle offsets and sizes before LLVM 18 objdump/readelf. See `build/audit.txt`, `build/*.isa`, `build/*.meta`, `build/SHA256SUMS`, `build/before/`. `git -C source apply --check --reverse ../8b.patch` verifies the saved diff against the modified tree.

`python3 -B build/test.py` generates the old down reference and builds the combined `tests/test_hy41_moe_m12.cpp` with `g++ -std=c++20 -O2 -march=native -ffp-contract=off -fno-strict-aliasing -DHY41_EMU -fsanitize=address,undefined -fno-sanitize-recover=all`. The manually switched emulator fibers run with ASan fake-stack use-after-return disabled. See `build/test_*_*_*.log`. The independent cases use the previous GU rows and down_rt kernels as references. CPU emulation does not prove hardware instruction rounding, memory-order behavior or speed.

## Verification results

- **PASS: 112 MoE cases, 539,940,672 compared bytes, zero differing bits (0 ULP on EMU), no ASan/UBSan diagnostics.** Each format triple ran every M from 1 through 12 on mixed routes plus M=12 disjoint and fully shared routes. All seven gate/up/down triples in `source/core/hy41_layout.hpp` were exercised: 16/16/18, 22/22/18, 22/22/21, 22/18/21, 18/18/21, 21/21/23 and 23/23/23, plus 22/18/18. Comparisons cover GU partials, plain activations, split x, boost masks, down partials and output including padding. `build/verify_tests.py` checks the logs; see `build/parity.txt`.
- **PASS: 4,900 rows_list cases**, including 4,108 invalid inputs, `tests/test_hy41_rows_list_m12.cpp` (`build/rows.log`). No change to that kernel.
- **PASS: 1,048,320 slot patterns**, all nonempty 12-bit masks × 256 slot seeds, 1,970,176 take-four passes, and 1,068 (M,D) grid coverage checks. `build/route_check.cpp` and `build/routes.log`. Build the latter check from the lane root with `g++ -std=c++20 -O2 -DHY41_EMU -fsanitize=address,undefined -fno-sanitize-recover=all -Isource build/route_check.cpp -o build/route_check`.
- **PASS: all nine ELF codebooks byte-identical to their controls**, unchanged static FP opcode counts, checksums verified. These checks complement the reference tests rather than establishing on-device parity.
