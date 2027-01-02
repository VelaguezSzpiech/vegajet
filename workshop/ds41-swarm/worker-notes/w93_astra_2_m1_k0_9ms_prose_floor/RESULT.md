# M=1 verify / depth governor — offline handoff

**Choose one patch.** The shared checkout moved from `821b8a4` to `2b2257e` plus staged tree/M12 changes during this lane. `lane.patch` passed `git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check` against that working tree. `lane-821b8a4.patch` passed `git -C base apply --check` against the requested clean `821b8a4` clone. The alternative preserves the original M12 policy; `lane.patch` preserves the newer M12 policy. No edits to the shared repository.

## Changes

- Under `VJ_DS41_VERIFY_M1_K0=1`, bind optional single-row WoB/AR and WoA/quant entries and the existing narrow MoE prep pair. Distinct entry names avoid passing M=1 to installed M2+ device predicates. Use the existing V5 W4A4 dot/reduction, FP16 TP3 protocol and HC finish. Keep the AR kernarg first and remap its epoch patch twice. Prefer WoA quantization into disjoint scratch over packing in every WoB tile. Allow inline WoB quant when the WoA fusion is unavailable. Missing fusions retain the verified unfused path.
- Fold eligible M1 HC + router_m1 into compact MoE prep and allow the fast standalone pre6. No switch to scalar TargetSeed. No global M2+ fusion flags needed.
- `CostAwareDepthGovernor::choose` vetoes zero after hysteresis until two actual acceptance observations, EMA < 0.75, last acceptance < 2 and last two mean < 1.5. If vetoed, verify the available draft up to the cap. Raw steps do not count as rejections. Accepted suffixes update the guard. `evaluate` remains the pure cost table; `choose_raw` is for an already pinned governor.

## Evidence and bounds

- CPU 40-layer **attention fixture only**: 160 packets -> 80 for both 2048 and 3072 local columns, all 40 epoch patches and their values preserved. MoE fold removes one more packet per eligible layer. At 40 matches of each the arithmetic upper saving is 120 packets (623 -> 503), not a measurement of the actual plan or a claim of 383 launches.
- `test_ds41_verify_wob_ar_v6_cpu`: 60 TP3 comparisons on pinned base, 120 on integrated base; both banks, HC and timeout. `test_ds41_verify_mega_fuse_cpu`: 36 byte-exact comparisons, 1,661,184 bytes. `test_ds41_verify_moe_prep_cpu`: 56 cases, 264 tokens including M1, route IDs, weights, compact slots and negative controls. All passed.
- Pinned `test_ds41_verify_vs_m1_parity` CPU MockBackend: 32/32 IDs and TP3 FP32 body bytes identical to M2/M6 row zero; mixed schedule 14/14 tokens, five M1 rows, zero scalar submissions, corruption controls. `mocklink.py` uses abort-on-call weak traps for unused dependencies rather than linking a GPU runtime. This synthetic body tests the engine commit path, not execution of HSACOs. See `final_mock.log`.
- `test_spec_cascade`: 2,716 checks passed. `test_spec_replay`: PASS. Pessimistic-confidence synthetic trace with actual mean 4.60: 0/10 zero decisions. Rejection trace: two real verifies then 62/64 zero decisions (three total proposal launches). The replay's 106.72 tok/s is seeded arithmetic excluding startup and proposal costs, **not** live throughput. No actual P_CODE_64 trace supplied.
- Host C++17 syntax checks passed, as did both privacy audits. CPU build commands in `cpu.sh`; offline HIP build in `build.sh`. No full CMake or GPU runs.

## gfx906 artifacts

`hsaco/` built from pinned source with TheRock hipcc `--genco --offload-arch=gfx906`. Both new entries registered in manifest and `hsaco_gates.txt`. All four passed the requested strict gate, ABI map checks, explicit offset 0, no scratch, SGPR/VGPR spills, FLAT or BFE64. See `final_gate.log`, `SHA256SUMS`.

| Object suffix | VGPR | LDS bytes | text bytes | host args |
|---|---:|---:|---:|---:|
| wob_ar_v6_m1 | 29 | 1252 | 4812 | 232 |
| woa_quant_m1 | 37 | 6912 | 5444 | 96 |
| moe_prep_fused | 37 | 10368 | 12408 | 272 |
| moe_prep_pre6 | 31 | 40 | 13100 | 152 |

**Outstanding silicon validation:** compare full 40L token streams, actual packet counts, GPU wait and total wall time on all tiers with `VJ_DS41_DEPTH_GOV=1 VJ_DS41_VERIFY_M1_K0=1`. Confirm zero P_CODE_64 raw steps and no code regression. CPU evidence cannot establish the 9.5–10.5 ms or 105 tok/s goals. At one token per step, 105 tok/s requires <=9.524 ms total on average without assistance from accepted drafts.
