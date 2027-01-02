# Hy4 TP3 · independent research note for Neon

13 Dec 2026 · Wave 2 snapshot · Information only, not a change of scope, priorities, review verdict or GPU clearance. This is a read-only analysis of the running campaign's own artifacts. No second controller, GPU experiment or worker was launched. All new speed hypotheses below are unmeasured.

## Later observation: Wave 3 is faster but not yet comparable

`hy4-opt-wave3/sweep.log` (SHA-256 `f23973df74578f21f65e78c7087d7ac4955eb1544b107cc237f7319175ed6b99`) shows 65.99 then 38.96 ms/token (15.2 then 25.7 tok/s). Its two output sequences agree with each other, but start `79 2651` rather than Wave 2's `198 3061`. Equal prompt lengths do not establish equal inputs. Without matched input IDs and generation settings this is neither a qualified speedup nor proof of a regression. If those inputs are identical, the first divergent token is already at index zero. Wave 2 remains the matched reference for this note.

## Strongest evidence: the cost moved

`hy4-opt-wave2/warm-arms.log` records unassisted nine-token prompt / 48 generated, two warm repeats per arm. Median decode duration divided by 48, excluding prefill:

|Arm|ms/token|tok/s|
|---|---:|---:|
|native-A|67.153|14.89|
|Wave 1|55.900|17.89|
|Wave 2|48.528|20.61|
|native-A return|66.963|14.93|

All eight emitted ID lists are identical across arms. Wave 2 is 38.38% and 37.99% faster than the controls; 15.19% faster than Wave 1. This is useful screening on one prompt, not isolated promotion-grade A/B/A, golden parity or proof of bitwise math. The two Wave sources differ in single-row RMS work distribution (`opt-wave{1,2}/vj_universal_vm.hip:208–235`); the IQ binaries hash identically. The incremental saving is 7.372 ms/token. This is stronger evidence for parallelizing serialized operations than speculative kernel-count savings.

The original and Wave 2 X-Ray reports show Norm/HC/Q 12.911 → 5.264 ms and latent attention 11.974 → 4.012 ms. Wave 2 still has 12.258 ms GEMV, 13.994 ms outside-program residual and 2.312 ms routing. These are separate instrumented profiles, not an additive speed forecast. The whole attention block took 22.98 and 24.19 ms in two *serialized* samples; these intervals include GEMV and other work, and are not ordinary decode timing. The 13.994 ms residual is not a measurement of launch overhead.

## 1 · What is left after dividing attention across GPUs?

The high-leverage distinction is between **dividing heads** and **dividing the output projection**. In the baseline, the 42 layers have 12 × 32 heads and 30 × 64 heads. Each head contributes 256 values after gating. Q8 blocks contain 32 values, so every head boundary is also a complete block boundary. This makes an order-preserving exchange possible in principle.

The two sampled steps on every rank reproduce a 720,691,200-byte discrepancy between Q8 descriptors and the whole-name ledger (slots 10,11,18,19). The corrected MLA projection subtotal consists of 0.219 GB common Q/KV input, 2.567 GB head-local gate and Q-B, 2.114 GB K-B/V-B expanded FP32 and **1.925 GB output projection** per rank per token. This is logical payload, not measured DRAM traffic. Source: `r02/safe-A/core/vm_lower_hy4.cpp:136–155`, `core/vm_engine.cpp:1223–1259`, `opt-wave2/vj_universal_vm.hip:445–452,754–769`.

|Counterfactual MLA layout|FP32 K/V GB|Ideal compact K/V GB|
|---|---:|---:|
|Replicated|6.825|5.273|
|Uneven heads, ordered gathering, replicated output matrix|3.754|3.220|
|Uneven heads plus complete output rows per rank|2.470|1.936|

Assumptions: conservative largest head share each layer (11/32 or 22/64), input projections replicated, complete 1,024-row thirds of the 3,072 output rows. Compact column assumes **both** matrices already have an exactly recoverable 34-byte/32-value representation and no padding penalty. Not established; a V-only change is not the compact column. No new quantization is assumed permissible. No additional cache, synchronization, decode or state costs are modeled.

The ordinary column split plus reduction is a distinct alternative: efficient but may reassociate sums. A numerical control is gathering the existing gated Q8 blocks and their float scales in global head order before the ordinary projection. With **output-row ownership**, each rank then computes complete dot products with the original reduction tree, exchanging complete FP32 rows before post-attention RMS. Logical unique vectors total 663,552 bytes and 516,096 bytes respectively across the 42 layers, before fan-out, flags or padding. That is not link traffic. The second exchange buys 1.284 GB less logical output weight per rank, equivalent to ~36.4 µs/layer at 840 GB/s; actual saved GEMV time versus exposed exchange latency decides the outcome. Small collectives can erase the benefit. The CPU check covers block and row ownership only, including rejected reversed/missing fragments, not device publication or sharded KV correctness. This comparison complements existing M1/M2 work, not a claim that the current patch implements it.

**Target implication:** adding the other rank-0 ledger entries unchanged to the most optimistic layout gives ~3.555 GB/token. At 840 GB/s the budgets are 4.2 GB for 200 and 2.8 GB for 300. Under a one-read, no-cache model this leaves little room at 200 and exceeds the budget at 300. It is not a hardware impossibility proof: logical bytes, cache hits, omitted reads, rank imbalance, reduction traffic and execution time are different quantities.

## 2 · Expert gate/up: same input, different weights

Both sampled steps contain 82 type-16 launches (9.40/9.73 ms serialized), versus 41 type-22 (4.98/5.18 ms). Gate and up take the same activation and IDs, each with 512 rows × 1,536 columns × 16 selected experts. The direct type-16 loop therefore requests **4.127 GB of logical FP32 activation operands per rank per token**, despite a tiny reusable input. It is likely cache-served; it is not 4.127 GB of HBM reads. `core/vm_lower_hy4.cpp:184–194`; `trials/r6/I1-LDS-GRID-DIRECT/src/ops/kernels/vj_vm_moe_iq.hip:145–155,189–211`.

An alternative to the previously register-heavy paired gate/up is **two adjacent output rows within one projection per wave**, retaining one input vector for two independent accumulation chains. Same weight base and no second descriptor. Each accumulator can retain lane assignment, FMA order and reduction tree. This could halve requested input operands, not total traffic or time. It loses if occupancy drops, the compiler already serves the loads cheaply, or decode dominates. Distinct from putting two unchanged packets in one submission. The meaningful discriminator is type-16 time and end-to-end change at identical outputs, with actual spill/register evidence.

A complementary CPU result: every sign code × grid entry × half passed the signed-byte test for IQ2_XXS (65,536 groups) and IQ2_S (524,288). The existing table matches parity-bit reconstruction; all grid magnitudes are nonzero and below 128. This verifies the nibble-masked packed sign transformation on these tables only. It does **not** justify quantizing FP32 activations or replacing the FP32 dot with an integer dot. The old I4 register regression remains relevant. Arithmetic sign reconstruction alone is not a demonstrated win.

## 3 · Routing: a bounded secondary opportunity

The router sees 41 single-row, 512-expert calls. The current top-16 path repeats a full winner search 656 times/token with two block barriers per round (`opt-wave2/vj_universal_vm.hip:349–425`). A tournament retaining local winners, or independent local top-16 lists followed by a deterministic merge, could avoid repeated full searches. Tie order is descending score then ascending ID; sigmoid bias affects selection, not the normalized weights. The exact ordered normalization and exceptional-value policy matter. The measured 2.312 ms bucket is an upper reference, not recoverable time: the lowering also puts routed-down projection in that phase. This is lower leverage than the first two opportunities.

## 4 · A numerical distinction that matters for certification

The multi-workgroup schedule and float4 reassociation are separable. The old lane owns k = lane + 64i; the vector path owns k = 4×lane + j + 256i. With a 512-element input, unit weights, entries [0,1,64] = [1,2^-25,-1] and zeros elsewhere, the CPU FP32 replay of these two XOR trees gives **2^-25 vs zero**. This is a concrete counterexample to universal bitwise equivalence, not evidence that the measured prompt diverged. A multi-workgroup scalar-order control would distinguish scheduling gains from arithmetic changes. The same issue applies to partial output reductions across cards.

## Reproduction

`python3 -B /srv/dev-bulk/builds/vj-independent-1213/wave2.py` reads pinned `hy4-opt-wave2/{warm-arms.log,xray_raw.jsonl}` and the pinned IQ tables, compares every ID, reconciles both sampled steps on every rank, and runs the arithmetic and ordering probes. Root for trial paths: `/srv/dev-bulk/builds/vj-raw-1212-230606/continuation24/neon/trials/`. The parent checkout is `../r02/safe-A`. Only this snapshot is assessed. No session steering, admission change, or promotion is implied.
