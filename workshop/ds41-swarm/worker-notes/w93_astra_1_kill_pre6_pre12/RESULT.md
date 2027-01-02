# MRI #1 — offline candidate for 821b8a4

**Wide fusion disabled. Pre6/pre12 optimized, not deleted. The <6 µs / 5× target is unverified.** No GPU or queue access, no full build. The host change requires rebuilding the runtime; replacing the two HSACOs alone does not disable fused12.

## What the MRI names actually measure

`cmake/hsaco_manifest.cmake` maps both pre symbols to `ops/kernels/vj_ds41_verify_flat_hc.hip`. `core/ds41_dispatch_hot.cpp` dispatches them for attention **before QKV**. Each token needs 24 × 20,480 FP32 projection FMAs, a 20,480-element square reduction, 20 Sinkhorn iterations and 5,120 collapse/RMS/output elements. These are not bucket sorts. Moving them into the later FFN router would violate data dependencies. `vj_ds41_verify_macro_router.hip` already builds the table in the router; `vj_ds41_verify_pmc_gu.hiph` consumes compact slots. A single ballot cannot cover all 72 wide routes.

## Changes

* `core/ds41_verify_macro.hpp` rejects HC/router folding outside M=2..6 before modifying packets, even if a fused12 object is available. `core/vm_engine.cpp` no longer loads/binds fused12. The wide macro router/activation pack and HC12 remain separate. Narrow fusion is unchanged.
* `vj_ds41_verify_flat_hc.hip`: pre-only specialization retains 26 × M packet geometry and 152-byte ABI. Even token indices handle two projections using the same weights, with a single-token odd tail. One last-arrival election per pair, one wave per live token in the winner. Same ordered FMA/reduction and Sinkhorn helpers. Collapse still runs independently per token; three stripes stay in LDS, two in registers. No global raw-image round trip. Existing symbols already registered at `hsaco_gates.txt:645,647`.
* For even M, projection weight load volume and arrival operations halve (25M → 25M/2 arrivals); raw scratch traffic drops by 40,960 bytes/token at source level. These are not HBM or timing measurements. Fewer active projection WGs and higher LDS use may hurt occupancy, especially at small M. Measure M=2..6/12 and compare full token outputs before adoption. No timing or no-regression guarantee.

## Evidence

`lane.patch` passed `git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check` at 821b8a4. `git diff --check` and `bash tools/privacy_audit.sh` passed. `SHA256SUMS` records the patch and objects.

`bash build.sh` uses TheRock 7.12 `hipcc --genco --offload-arch=gfx906` with manifest defines, unbundles the ELF and runs the requested strict gate. Final `python3 /srv/dev-bulk/vj-ds41-swarm/repo/tools/vj_strict_gate.py --max-vgpr 40 hsaco/*.hsaco` passed:

| HSACO suffix | VGPR | SGPR | LDS B | text B | scratch / spills / FLAT / BFE64 |
|---|---:|---:|---:|---:|---|
| pre6 | 40 | 56 | 12368 | 6384 | 0 / 0 / 0 / 0 |
| pre12 | 40 | 50 | 12368 | 5964 | 0 / 0 / 0 / 0 |

`notes6`, `notes12`: by-value arg offset 0, size 152, zero private segment and register spills. `isa6`, `isa12`: no FLAT or signed/unsigned BFE64.

CPU verification from `src/` with `clang++ -std=c++17 -O2 -ffp-contract=off -I.`:

* `tests/test_ds41_verify_moe_prep_cpu.cpp`: **0 byte mismatches in 6,144 bucket stress cases** (1,024 each at M=2,3,4,5,6,12), including all dropped, all equal, all distinct, randomized duplicates and negative IDs. Compact ballot model vs insertion schedule, wide collect/rank vs independent stable grouping. One-bit corruption detected. Also passed 48 router cases / 256 tokens including ties, IDs, weights, logits, activation checks and fold policy with fused12 present/absent.
* `tests/test_ds41_verify_macro_fused_cpu.cpp`: PASS, including 10,000 top-6 fuzz vectors and narrow packet folding.
* `python3 check_projection.py` from work root: extracted actual `project` helper with CPU load/barrier shims; all 204,800 FP32 lane quads matched unpaired scalar FMA chains bit-for-bit, including odd tails and x². Negative control passed. This does not simulate GPU fences, LDS, or end-to-end execution.
