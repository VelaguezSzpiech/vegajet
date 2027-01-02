# M=1 dual — offline handoff

Try **tile_pair.hsaco** first, then **tile_k.hsaco** under the same `vj_ds41_sol_dual.hsaco` swap name. Both export `vj_ds41_sol_dual`, one 160-byte argument at offset 0, wave64, unchanged 104 × 512 launch (53,248 workitems). Use the new ELF's static LDS size, not the baseline's. No engine diff.

| gfx906 | VGPR | SGPR | LDS B | text B | MUL32 | static x4/wait |
|---|---:|---:|---:|---:|---:|---:|
| baseline |40|90|6644|—|3|2.07|
| tile_pair |38|88|20720|8572|0|0.79|
| tile_k |40|88|20720|8532|0|0.75|

Both passed `compile_hsaco.sh --max-vgpr 40`: zero private segment, spills, flat loads, BFE64 and drain hazards. Both retain the low-x4/wait diagnostic. Static ratios include epilogues and count the new rolled mix loop once rather than 10 copies; they are not dynamic throughput.

* Collapse: cache H-derived FP32 y once, saving 81,920 B of logical H reads per projection WG (4,587,520 B/launch, not necessarily HBM). Save the first 512 vectors in registers before the partials barrier, reuse their LDS for PackedRow, duplicate the ordered inverse, and fuse adjacent-lane byte permutation and exact bounded integer correction into Q8. Three barriers instead of four; LDS fits three groups/CU. Original five FMAs, partial order, Q8 functions and full reduction masks retained.
* Pair issues both rows' W4 and scale reads before waiting (vmcnt 3 then 0); ISA rereads LDS activations for row two. K carries one block ahead; ISA waits for current before issuing next, then overlaps it with dot work. Both keep lane+32k order and use a bounded u24 row multiply. No speculative weight reads across collapse.
* `kMix=48` already splits **24 rows** two ways, with only 128 active threads per WG. Four cacheable x4 loads per mix-loop wait, versus baseline streaming H. Remaining SLC reads are streaming W4/scales, cross-WG partials and final RMS input, not shared H/gamma. Last-arrival Sinkhorn can still be a tail; no offline evidence identifies the straggler or establishes a need for a grid change.

`check.py` compares ELF metadata, CPU-models packing with a corruption control, and runs extracted projection loops against `tb_row_lane`: 458,752 bit-exact lane checks passed. See `check.log`, `*.isa`, `*.log`, `SHA256SUMS`. Repository privacy audit passed. **No GPU run:** full output/token parity and latency, including the <20 µs target, remain unverified. Check all outputs byte-for-byte before accepting timings.
