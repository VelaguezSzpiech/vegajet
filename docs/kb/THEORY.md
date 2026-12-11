# Measured silicon limits

These are rig observations, not defaults. Recalibrate on the installed topology and clocks. For parallel sharding, the ideal transfer floor is `max(rank_bytes / rank_GB_per_s)`, not total bytes divided by a single card's bandwidth.

| Probe | Measurement | Scope |
|---|---:|---|
| Peak pure HBM2 stream, 480 workgroups | **955.38 GB/s per card** | Measured on one gfx906 MI50 (GPU 0); [probe](../archive/plan/UNIVERSAL_SPEED_OF_LIGHT_PLAN.md#5-live-execution-status--measured-progress-featuniversal-engine). Not a measured value for every card. |
| Warm HBM2 read, TP=3 | 841.6 / 841.2 / 840.5 GB/s (2.52 TB/s aggregate) | [Reference calibration](../RIG_POLICY.md#calibration-2026-12-11-1930-all-cards-at-1140-mhz-200-w-caps-warm), 200 W per card, 1140 MHz. Use `hw_profile.json` for placement (~33.3% per rank). |
| BAR0 peer all-reduce, FP16, 6 KiB, TP=3 | 12.09 µs best, 12.12 µs mean | 64 rounds, zero verification errors; [probe](../qwen4_deep_telemetry_audit.md#2-platform-read-only-probes) |
| 25 GiB streaming span | 816 / 715 / 819 GB/s | Older calibrated read probe with TLB pressure on the same GPU class; [probe](../qwen4_deep_telemetry_audit.md#hbm2-read-probe-vj_qwen4exp_gpu-none---hbm-probe-gbs-25-mhz-gpu-clock-calibrated-against-host) |

The 24,576-byte per-kernel gate is a software budget, not a measured hardware ceiling. Effective bandwidth from estimated bytes is not a hardware counter.

## Read-only gfx906 code-object size inventory

A symbol-table inventory of the existing `gpu-gate/hsaco` build used `llvm-objdump-18 -t`: global `.text` function symbol sizes are per-entry machine-code bytes, and corresponding `.num_vgpr` absolute symbols report VGPRs. The manifest supplies the classification; this is not a measurement of I-cache misses or execution time. All 65 non-frozen objects present were inspected (324 global function variants); all had VGPR symbols. Two existing objects, `vj_vm_diag_hash` and `vj_vm_hy4_lean`, contain 13 entry variants absent from the current manifest; these may be stale artifacts and are not evidence of gate coverage. Frozen `vj_qwen4exp` was excluded. Build-directory inventory is not proof that every listed object is dispatched in a particular runtime configuration.

The following entries are within 2,000 bytes of the 24,576-byte budget. Values are bytes/VGPR. These are symbol sizes, not the combined `.text` section size. Decode candidates and verify-only variants are listed separately; variants of a source may have different machine-code sizes.

| Object(s) | Decode entry | bytes / VGPR |
|---|---|---:|
| `vj_universal_vm`, `vj_universal_vm_nolicm` | `vj_vm_qsa_block` | 24436 / 52 |
| same | `vj_vm_gdn_block` | 24344 / 60 |
| same | `vj_vm_mla_block` | 22780 / 52 |
| `vj_ornith_super_x` | `ornith_m1_gqa_super_kernel_x` | 24392 / 53 |
| same | `ornith_m1_moe_super_kernel_x` | 24324 / 63 |
| same | `ornith_m1_moe_super_q3_kernel_x` | 23464 / 62 |
| `vj_ornith_gqa_kvq` | `ornith_m1_gqa_super_kvq_kernel` | 23872 / 57 |
| `vj_ornith_super_l` | `ornith_m1_moe_super_kernel_l` | 23420 / 63 |
| same | `ornith_m1_gqa_super_kernel_l` | 22660 / 60 |
| `vj_ornith_mega` | `ornith_m1_gdn_moe_loop_q3_kernel` | 23096 / 61 |
| same | `ornith_m1_gqa_moe_q3_kernel` | 23072 / 64 |
| `vj_vm_straight_w4` | `vj_vm_moe_tp_straight`, `vj_vm_gdn_straight` | 23688 / 61, 23512 / 55 |
| `vj_vm_straight_prof` | `vj_vm_moe_tp_straight`, `vj_vm_gdn_straight` | 23028 / 60, 23268 / 47 |
| `vj_vm_straight` | `vj_vm_moe_tp_straight`, `vj_vm_gdn_straight` | 22628 / 60, 22752 / 47 |

| Object | Verify-only entry | bytes / VGPR |
|---|---|---:|
| `vj_vm_verify_straight_w4_prof` | `vj_vm_gqa_verify_straight`, `vj_vm_gdn_verify_straight` | 24208 / 56, 22924 / 56 |
| `vj_vm_verify_straight_w4` | same | 24140 / 56, 22852 / 56 |
| `vj_vm_verify_straight_prof` | same | 22832 / 56, 23880 / 56 |
| `vj_vm_verify_straight` | same | 22760 / 56, 23796 / 56 |
| `vj_vm_verify_w4` | `vj_vm_verify_gdn_block`, `vj_vm_verify_attn_block` | 23976 / 64, 23072 / 64 |
| `vj_vm_verify` | same | 23588 / 64, 22724 / 64 |

There are 71 manifest-classified streaming entry variants at 40 VGPR or less in this inventory, including the independent `ornith_gemv_q4a8_m1_w32_kernel` (2516 bytes, 38 VGPR) and `vj_gemv_q8_dp4a_kernel` (640 bytes, 22 VGPR). These are separate entry points, unlike GEMV helpers inlined into fused kernels. Source extraction does not reduce a fused entry's machine code or register count.

The near-cap decode code was modularized in place: packed GEMV for universal VM, persistent Q4A8 GEMV for GQA-KVQ and Super X/L, shared Q3 MoE in Mega, and HC/MoE phases for the straight variants. Clean TheRock gfx906 builds against `8304bdf` matched `.text` bytes and VGPR symbols for all 10 modified code objects, including the unchanged default of the new sub4 launch-bound knob (1052 B / 21 VGPR maximum). Strict ISA, including zero SGPR/private spill and zero LDS-direct dword loads, passed on those objects. Mega's stricter entry-plus-callees gate remains at 24,556 B and 24,532 B. No live decode dispatch was performed for this comparison.

A full strict scan also sees the unchanged experimental `vj_w75_vocab_q4a8.hsaco`: a matched parent rebuild reported 100 SGPR spills, and its `.text` and VGPR symbols were unchanged. The native lane gate permits that legacy exception; Tier 0 still rejects it when selected. The parent-matched Tier 0 check on the 10 affected objects does not modify that exception or its strict rejection.
