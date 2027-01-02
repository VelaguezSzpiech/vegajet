# M=12 offline candidates — 5d20625d7095045384240762ea6c96fa63e95c1e

`lane.patch` passed `git apply --check` against the requested repo HEAD above. `hsaco/` contains four unbundled gfx906 objects. No GPU execution, timing, or end-to-end parity claim. `checks.log`, `final-build.log`, `SHA256SUMS` record verification. All edits and builds are isolated under this directory.

| Target | VGPR | LDS B | Module .text B | Change |
|---|---:|---:|---:|---|
| head_batch_m12 | 40 | 16144 | 7920 | Two six-token passes reuse the M6 64-block SoA staging bank; full 12-token winners, one grid/peer exchange. Replaces the first-24-block cache and per-row activation fallback. Reads weights twice; test bandwidth impact. |
| seed_q8wave12 | 36 | 0 | 14392 | Two uniform bursts instead of three at 12. Clamp inactive tail reads to last valid token and suppress tail stores. |
| pmc_gu12 | 37 | 10752 | 15180 | Select each loader's token by rank once per panel rather than packing a scalar map and extracting in the K loop. Preserve ascending output order and singleton specialization. HEAD already has six-owner panels; do not credit that earlier improvement to this patch. |
| pmc_down12 | 36 | 15704 | 5960 | Compact owners in stable order once per expert per WG, not per 32-row tile. Reuse classification LDS for activations after the publication barrier; remove one barrier per tile. |

All 11 entry points passed `vj_strict_gate.py --max-vgpr 40` and explicit ABI maps. Zero spills, scratch, FLAT or BFE64. Whole ELF text sections independently checked. Rebuild from this directory with `bash build.sh head seed gu down` (TheRock hipcc --genco --offload-arch=gfx906, then clang-offload-bundler); see checks.log for the final gates.

## CPU evidence

`clang++ -O2 -std=c++20 -ffp-contract=off work/tests/test_ds41_m12_schedule_cpu.cpp -o oracle && ./oracle` passed 162,815 FP32 bit comparisons, head token winners, 4,095 nonempty owner masks, widths 7–12 and chunk boundaries. `-DCORRUPT_SEED` deliberately changed one result by one ULP and failed the assertion (134). The new test models the changed schedules with synthetic dots and unchanged reduction order, not GPU code execution. GU/DOWN checks compare the source and destination mappings of precomputed reductions. Existing CPU tests `test_ds41_verify_pmc_kill_cpu`, `test_ds41_verify_m12_cpu`, `test_ds41_head_batch_cpu`, `test_ds41_verify_compact_cpu` also passed, including packed GU/DOWN arithmetic checks. Privacy audit passed.

## Handoff

No WOB/AR fusion: the upstream w90 merge reports a regression for v6; changing cross-rank scheduling is not a clean offline extension. See DIAGNOSIS.md for a rejected GU variant. Benchmark each object separately against current HEAD with identical acceptance traces and exact token/logit checks. The measured targets are unverified. Even if all four requested times are reached, the supplied baseline falls by 8.10 ms to 36.52 ms, not 25 ms. Another 11.52 ms would be needed before accounting for draft and other step costs.
