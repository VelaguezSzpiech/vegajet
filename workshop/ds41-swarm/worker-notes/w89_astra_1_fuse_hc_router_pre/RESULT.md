# DS4.1 Verify MoE prep — offline result

**Partial performance objective.** `VJ_DS41_VERIFY_MOE_PREP_FUSE=1` opts into a single HC6 + macro-router + GU prep dispatch for eligible M=2..6, plus a separate flat attention pre6. Default off. M=12 keeps its existing path. No silicon timings or device parity claims. The 2.5–3.5 ms/step target and elimination of the 33 µs pre6 stall are **not established**.

## Why two launches

`core/vm_lower_ds41.cpp` emits the attention `hc_pre_fused` before QKV, then the attention→FFN HC boundary after attention/WoB. `core/ds41_dispatch_hot.cpp` maps the former to PMC pre6 and the latter to an AR plus PMC hc6 tail. `core/vm_engine.cpp` promotes router logits/top6 to onepass and `core/ds41_verify_macro.hpp::fold_gu` folds GU prep into it. Only then are the HC6 and router packets adjacent. PMC pre6 is a 24×20480 projection, x², Sinkhorn, collapse and RMS/quant producer, not a bucket sort. Removing it or moving it past attention would change model dataflow. The actual compact bucket builder is `Schedule::build_ws` in the router's last WG.

The new fold preserves the AR packet and template patch guards, requires FP32-only HC output, 5120 columns, cached sigma, 16–192 experts and a valid macro GU fold. Unsupported pairs retain normal lowering. Use the existing split-boundary, PMC, compact GU and macro settings; pruned/adaptive passes blocking macro GU cannot use this fold. The template key includes the new flag. Both code objects must be installed before backend open.

- `hsaco/vj_ds41_verify_moe_prep_fused.hsaco`: 25 mix WGs per token triple issued first; independent 4-wave router WGs own four rows for **one** token, not all M serially. Two raw stripes cached in LDS, three recomputed. Four WGs per token pack disjoint Q8 quarters directly from normalized LDS. One WG writes the FP32 image. Separate self-resetting counters for mix and last-router Top6/compact schedule, no grid spin. M4/E136: 50 + 136 WGs. Saves one dispatch per eligible layer. Tradeoff: repeated HC reads (~17.8 MB of logical collapse reads at M4/E136 before caching) and additional BF16 weight traffic vs token pairs; benchmark before adoption.
- `hsaco/vj_ds41_verify_moe_prep_pre6.hsaco`: standalone specialization of existing `run_flat<true>`, 26 WGs/token instead of 10, paired dot loads in 10 rounds instead of 20. Does not require enabling unrelated flat kernels. It does not remove a dispatch.

## Evidence

TheRock hipcc `--genco --offload-arch=gfx906 -O3 -fuse-cuid=none -mllvm -disable-machine-licm`, local copy of `fast_lab/compile_hsaco.sh` with include root redirected to WORK. Pre6 source `vj_ds41_verify_flat_hc.hip` also takes `-DVJ_MOE_PREP_PRE_ONLY`. No CMake builds or GPU runs.

|object|VGPR|SGPR|LDS B|.text B|explicit kernarg @0|strict gate|
|---|---:|---:|---:|---:|---:|---|
|fused|37|92|10368|12408|272|PASS|
|pre6|31|76|40|13100|152 (408 incl. hidden)|PASS|

`python3 ../repo/tools/vj_strict_gate.py --max-vgpr 40` passed separately for both. Also gated with the ABI map. `llvm-readelf`/`llvm-objdump`: zero SGPR/VGPR spills, scratch, FLAT and BFE64. Diagnostic audit: no terminal drain or hazards, low x4/wait warnings (0.52, 1.21). See `fused.log`, `pre6.log`.

`clang++ -std=c++17 -O2 -ffp-contract=off -I. tests/test_ds41_verify_moe_prep_cpu.cpp -o prep_cpu && ./prep_cpu`: PASS, 40 cases / 160 tokens, M2..6, E16/135/136/192, random and tied. Bitwise identical modeled normalized rows, both Q8 layouts, logits, expert IDs, weights and all initialized compact slots. CPU reference uses repository onepass and compact schedule; comparison models the fused stripe/FMA order, halfwave selection and ballot schedule. One-bit corruption controls rejected. Packet fold and fallback checks passed. This tests CPU algorithms, not compiled GPU execution, hardware math or inter-WG visibility. Existing `test_ds41_flat_fuse_cpu` (including pre6) and `test_ds41_verify_macro_fuse_cpu` passed. C++17 syntax-only checks of both changed host TUs passed. Privacy audit passed on the isolated patched source snapshot (history unavailable).

## Patch handoff

`lane.patch` is the full change, `git apply --check` passed against a clean archive of repo HEAD `92b74550a7cc39627eddacea23e93b45761e7b3a`. The shared working tree independently staged an earlier copy during this run. **Do not reapply the full patch there.** `oracle-update.patch` is only the later CPU test additions (Q8, halfwave, GU fold) and passed `git apply --check` on that staged tree. Keep both `moe_prep` and `combine_rq` cache-key comparisons when resolving the parallel lane merge. No shared repo edits by this worker.
