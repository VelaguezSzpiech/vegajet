# Independent Hy4 research · a compact four-weight table without activation quantization

13 December 2026 · offline experiment · information only, not a change to Neon's plan or GPU permission. This work used the local model, decoder, traces and compiler. No external model, GPU run, project edit or cross-session action.

## Decision in brief

The first Wave 9 DP4A experiment did not establish a speed win. A separate path trades weight traffic for simpler decoding while keeping FP32 activations. The strongest candidate for this particular trade is the down projection on its own. **CPU numerical check passed; gfx906 code generation passed for an isolated inner product. No device performance claim.** The layout is a research representation in memory, not a new disk format or an approved runtime change.

## What the actual runs show

`hy4-opt-wave9-dp4a/warm-arms.log`: two 48-token control decode durations 1608.7/1593.5 ms, two candidate durations 1807.7/1582.3 ms. Dividing 48 by the median duration gives 29.98 vs 28.32 tok/s. The best DP4A trial is slightly faster than the best control, but both repetitions of each arm agree only within that arm. At token 20 the Wave 5 reference emitted 9297, the control emitted 3334 and DP4A emitted 4209. The discrepancy between control and candidate is in the same warm run. The older discrepancy with Wave 5 needs matched input IDs and settings to establish its cause. No returning control here. X-Ray outside-program time 8.547 → 8.138 ms is diagnostic, not a steady-state throughput claim. The integer weight alphabet alone does not ensure exact products after requantizing activations.

## Alternative: four signed IQ2 values in one lookup

Every member of the signed grid alphabet is one of ±8, ±25, ±43. Four values have at most 6⁴ = 1,296 combinations. A 5,184-byte table of packed signed quartets suffices. At load time each quartet becomes one 16-bit record: bits 0–10 base-six table index, bits 11–14 original four-bit subscale, bit 15 reserved zero. The original FP16 block scale stays separate. This yields 130 bytes per 256 weights. The device reads an aligned record per lane, gets the signed quartet, applies the original scale and keeps the existing four consecutive FP32 FMA operations per lane. No activation quantization or cross-lane reassociation. The record encodes decoded values, not necessarily every redundant original disk bit. A production packer would validate the index before publication and retain the original layout as fallback.

`quad.py` sampled the two actual local Hy4 AD-IQ2 shards: 41 gate, 41 up, 41 down matrices. Four expert IDs and three rows per matrix. `quad.cpp` compares against the existing `vmmath::iq_weight` CPU decoder with separate data unpacking and the same FP32 ordering. 2,267,136 weight comparisons and 2,460 partial dot products passed bitwise, plus flipped-sign negative controls and all 1,296 × 16 table/subscale combinations. Activations were deterministic CPU probes, not captured model inputs. Sample SHA-256 ef2adfe4fd920df1dd6fd3dc5166d3273177824d39af86dac19bae5e75b0aa65. This is not exhaustive over the model.

`quartet-device.cpp` compiled to gfx906 assembly offline: down 18 VGPR, gate 21 VGPR, 20 SGPR each, zero reported spills and private bytes. These are isolated dots, not full kernels. The device probe assumes valid records, 256 threads and preselected inputs, and omits dispatch, expert address logic, fusion and full safety checks. It is not a loadable replacement. A dependent lookup or larger working set could completely offset the benefit.

|Repacked scope|Extra GiB/card if balanced|Extra active MB/card/token|
|---|---:|---:|
|Down only|2.883|96.73|
|Gate and up only|7.688|257.95|
|All|10.570|354.68|

These are replacement deltas, not dual-residency costs. No allowance for scratch, cache or allocator padding. Actual available VRAM was not tested. Down alone pays the smallest bandwidth premium and preserves the successful gate/up fusion. A convincing outcome would include actual selected binary, bitwise operator checks with captured activations, matched full token IDs, and a gain against both flanking controls. The compact path remains preferable if the lookup misses or the extra traffic costs more than decoding.

## The larger constraint: a second multiplier cannot come from MoE alone

Wave 8 REAL: 33.023 ms instrumented wall, 8.547 ms outside the program. Even deleting that entire interval leaves 24.476 ms (~40.86 tok/s); 55 needs 18.18 ms. At least another 6.29 ms would be necessary elsewhere even in that unrealistic case. Serialized intervals in the two samples: attention 13.41–14.21 ms; FFN 12.25–12.28 ms; expert gate/up 4.65 ms; down 3.58 ms. These overlap other profiling categories, not additive times.

One separate execution opportunity: `core/vm_lower_hy4.cpp` places two sequential reductions on independent routed and shared output vectors for each of 41 layers. The vectors have 1,536 and 3,072 entries; the shared result is only needed at the residual add. A joint exchange with distinct ordered slices or overlap with the routed-up projection is mathematically plausible. Existing buffers have model-width capacity and the two-bank epoch protocol assumes at most one operation of skew (`ops/kernels/vj_vm_ar.hpp:166–172`). A naive concatenation or concurrent reuse of the current flags is not valid. Even removing all measured reduction cost would not supply the multiplier.

## Byte-budget check

Replacing the Wave 8 REAL Q8 aggregate with sampled Q8 descriptors gives ~3.575 / 3.509 / 3.483 GB logical payload per rank per token. This corrects Q8 only; not a DRAM counter or proof of mandatory traffic. At 840 GB/s the largest rank implies 4.256 ms if read once entirely from HBM. 200 tok/s would require 715 GB/s from that rank; 300 would require 1,073 GB/s. More compact representations, reuse or reduced work would matter at 300 under those assumptions. All-quartet expansion pushes the ideal streaming time to 4.678 ms, so this is a latency experiment, not a bandwidth miracle.

## Reproduction on this host

Working directory `/srv/dev-bulk/builds/vj-independent-1213`. CPU check: `python3 -B quad.py`. Compile-only: `/srv/dev/opt/therock-7.12/lib/llvm/bin/clang++ -target amdgcn-amd-amdhsa -mcpu=gfx906 -nogpulib -O3 -ffp-contract=off -S quartet-device.cpp -o quartet.s`. The script reads installed models and the local trials path specified in its header. No GPU tool or kernel launch required. Timings refer to the named artifacts, not every later iteration.
