# VegaJet state

## Merged factory — `d91f0ff` (2026-12-11)

HY4-Flash raw M=1 anchor: **71.90 ms/tok**, Spec 08 (`49aafb2`), strict 16/16 parity. This is the starting point, not a factory speedup. The [reference rig](RIG_POLICY.md) delivers 2.52 TB/s warm HBM2 across three MI50s at 200 W each, 1140 MHz MCLK. Harness stop: 75 °C HBM; UE and DE must both stay zero.

From a clean checkout with trusted worker and reviewer commands, run `tools/vj_auto.py --model <gguf>` ([setup](kb/LOOP.md#model-driven-controller)). The controller compares the static plan with `VJ_PLAN_AUDIT_JSON` live evidence, ranks [X-Ray](VJ_XRAY.md) shapes and generates specs. The loop injects structured `judge_feedback.json` into the next `TASK.md` after rejection.

- Private `<worktree>/build-*` directories share ccache with `CCACHE_BASEDIR=/srv` and `CCACHE_NOHASHDIR=1`. Earlier reference: 98.5% hits / 26 s. Certification build (CLI and ISA tools): 204/206 hits, 25.751 s. Configured Tier 0: 47.4 s. Tier 2 on an existing build: 43.0 s (333 passed, 4 skipped, 0 failed).
- Tier 3 `--warm-hsaco` resident-weight negative control: 223.9 s versus the supplied 399 s cold reference. All nine 48-token sequences matched; the slower candidate did not promote. Host changes require cold loads, warm wins require cold confirmation. Separate cold repeatability: 394.0 s.

## Starting queue: 11 live Plan Audit findings

Capture `fcert-scan1/live_audit.json`, in file order. Locations are relative to `core/` at capture time. Layer counts overlap; zero means no layer ID was attributed.

| Category | Site | Observed decision | Layers | Sites |
|---|---|---|---:|---:|
| `bytecode_fallback` | `vm_engine.cpp:3740` | Unsupported MoE sequence; stages and scratch not bound | 42 | 83 |
| `bytecode_fallback` | `vm_engine.cpp:3859` | M=1 vj_vm_attn_block with 6 non-barrier ops did not match a straight-line descriptor | 0 | 1 |
| `bytecode_fallback` | `vm_engine.cpp:3859` | M=1 vj_vm_aux_block with 1 non-barrier ops did not match a straight-line descriptor | 41 | 41 |
| `bytecode_fallback` | `vm_engine.cpp:3859` | M=1 vj_vm_engram_block with 5 non-barrier ops did not match a straight-line descriptor | 4 | 4 |
| `bytecode_fallback` | `vm_engine.cpp:3859` | M=1 vj_vm_ffn_block with 11 non-barrier ops did not match a straight-line descriptor | 42 | 42 |
| `bytecode_fallback` | `vm_engine.cpp:3859` | M=1 vj_vm_ffn_block with 8 non-barrier ops did not match a straight-line descriptor | 41 | 41 |
| `bytecode_fallback` | `vm_engine.cpp:3859` | M=1 vj_vm_mla_block with 21 non-barrier ops did not match a straight-line descriptor | 42 | 42 |
| `format_downgrade` | `vm_engine.cpp:139` | `VJ_IQ_PACKED` instead of lossy `VJ_Q4_DOT8`; lossy requantization off | 41 | 123 |
| `replicated_mixer` | `vm_engine.cpp:126` | TP=3 mixer replicated (64 query heads, one KV head) | 42 | 42 |
| `replicated_mixer` | `vm_split_policy.cpp:268` | `indexer.` / `indexer_` replicated rather than rank-local with common global top-k | 12 | 72 |
| `standalone_launch` | `vm_engine.cpp:154` | Dedicated `MoeIq` expert GEMV outside fused VM | 41 | 123 |

## Starting queue: 12 latent-attention cards

`vj_xray.py run --emit-specs` generated these files from 86 `xray_shapes.json` records. Ranked by estimated `wasted_ms`, not guaranteed savings. The 64-head rows use window 512; 32-head rows use window 0. `vj_judge.py --tier 1 --from-xray` replayed **one** exact selector (`vm_ops`, `hc_post_ind_4x3072` in `vj_vm_ffn_block`), not 13. The 12 cards have no exact latent-attention fixture at this revision.

| File | Heads | Tokens | Wasted ms |
|---|---:|---:|---:|
| `auto_latent_attn_4fb05f4b917076cf.json` | 64 | 51 | 1.8515 |
| `auto_latent_attn_83b526f347071555.json` | 64 | 43 | 1.7000 |
| `auto_latent_attn_c4402425e462c958.json` | 64 | 35 | 1.5557 |
| `auto_latent_attn_31a9eb8cb92d784e.json` | 64 | 27 | 1.4072 |
| `auto_latent_attn_15b1d0aac0ab3531.json` | 64 | 19 | 1.2580 |
| `auto_latent_attn_43c7e6375da89976.json` | 64 | 11 | 1.1101 |
| `auto_latent_attn_0ba1b8d372f7c0b7.json` | 32 | 51 | 0.7582 |
| `auto_latent_attn_8990beabaf39617e.json` | 32 | 43 | 0.7001 |
| `auto_latent_attn_b943a4dd1a93a536.json` | 32 | 35 | 0.6444 |
| `auto_latent_attn_54fcf1a80d969bfa.json` | 32 | 27 | 0.5854 |
| `auto_latent_attn_498d9deba5a05b11.json` | 32 | 19 | 0.5267 |
| `auto_latent_attn_6d71bfddefe8551a.json` | 32 | 11 | 0.4683 |

## Closed historical incident — 2026-12-11 19:31 CET — `doctor --bench`

**Closed by owner waiver of root-cause certification. Do not recreate the fault.** The second back-to-back calibration returned estimates for all three ranks. The kernel journal recorded CPF permission faults. The addresses were consistent with a reconstructed AQL control-page layout. A queue control-page teardown race is suspected, not proven. The original executable was replaced and the calibration wrapper discarded unfiltered stderr.

The factory now drains submitted queues after partial dispatch failures and refuses to replace the hardware profile with invalid measurements. Six protected follow-up calibrations produced measured bandwidth on all three cards with no new faults. This is regression evidence, not proof of the initiating cause.

Preserve teardown order: issue `AMDKFD_IOC_DESTROY_QUEUE` before unmapping the queue control page or closing the associated device file descriptors. Calibration wrappers must preserve complete stdout and stderr separately, plus the original process exit status, before filtering a copy for display. Do not pipe the only diagnostic stream through `grep` or `head`.
