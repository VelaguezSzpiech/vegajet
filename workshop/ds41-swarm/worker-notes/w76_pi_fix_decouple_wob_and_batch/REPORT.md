# W76 fix: decouple WO-B from fused raw mega + keep raw SOL prefill batched

Workdir: `/srv/dev-bulk/vj-ds41-swarm/w76_pi_fix_decouple_wob_and_batch`
Deliverable patch: `fix_decouple_wob_batch.patch` (93 KiB)
Baseline: current `/srv/dev-bulk/vj-ds41-swarm/repo` (patch passes `git apply --check` there).

## Root causes fixed

1. **Dropped `wo_b` (`pending_wob`) on the fused raw/SOL receiver.**
   When `wob_receiver == li`, the decode plan folds the `trunk_gemv` WO-B push into
   `vj_ds41_raw_wob_mega` via `pending_wob`. `s.ds41_prefill_split[li]` only contained
   `vj_ds41_sol_mega` (boundary + router), so prefill never wrote `hc.partial` (`mo`).
   The router then read uninitialized/NaN memory and emitted IDs such as `1061441724`
   outside the 136-expert bank.

2. **`sol_dual` and `raw_mega` fell back to per-token scalar replay.**
   The previous split was `token_rebase = true` only, so prefill replayed 256 scalar
   launches per layer instead of using the batched trunk kernels; this exceeded descriptor
   staging and destroyed Astra #4's ~1,070-packet batched prefill.

## Implementation

- `core/vm_engine.hpp`: `Ds41PrefillSplitPart::batch_tag` and
  `Ds41PrefillSplit::wide_parts` hold M-token batched decomposition descriptors while
  `parts` remains the exact scalar fallback.
- `core/vm_engine.cpp`:
  - **SO-B producer split**: the skipped `vj_ds41_raw_wob` producer split is always
    created (with a defensive synthesis from `pending_wob` in `raw_mega` if a plan variant
    skipped the adjacent producer). Narrow chunks replay exact `vj_ds41_raw_wob` per
    token; wide chunks run the fused fp32→Sub4 quant + W4A4 GEMM (`quant_batch_kernel` +
    `gemm_q4_kernel`) through `ds41pf::project(kTagTrunkGemv)`.
  - **`sol_dual`**: exact scalar `vj_ds41_sol_dual` per token for narrow; wide parts are
    `kTagHcPreFused` + `kTagDualQkvRms` (HcPreV2/Q8 → dual W4A8 projections + batched
    `verify_rms_pair`).
  - **`raw_mega`**: exact `vj_ds41_sol_mega` per token for narrow; wide parts are
    `raw_boundary` + `router_super`, emitted by `emit_raw_mega_wide` as one M-token
    `vj_vm_batch_ar_kernel` (SYSTEM/BAR0 fence, monotonic epoch, AR descriptor upload) +
    batched `hc_post` + `hc_pre_fused` + `verify_router_logits` + `verify_router_top6_136`.
  - **Raw attention chain / index tail**: `ds41_prefill_trunk.hpp` supports synthetic
    split rows (`sd_override`/`bytes_override`) and recognizes `vj_ds41_sol_chain` /
    `vj_ds41_sol_csa`. `compact_qh` also accepts `kTagAttnChain`, allowing `promote()` to
    replace the scalar chain with batched `gemm_q4` + long rope + CSA attention.
  - **Raw idx_score_select**: batched decomposition (`fp4_row_fast_m`, `idx_score_m`,
    `idx_select_fast_m`) using per-token `ds41_tok_state` slots.
  - **Grouped MoE router download**: reads each token's first `routed_k` entries at the
    value's physical slot width (544 B for raw SOL mega's 136-float id/weight slots;
    24 B for verify/plain plans).
  - `core/fast_prefill_engine.cpp`: legacy descriptor staging raised from 64 KiB to
    8 MiB (the 12 MiB turbo path is preserved). This keeps the exact `BATCH_TRUNK=0`
    fallback at M=256 alive: it stages one embedded HcPreV2/router table per token per
    layer (~5.3 MiB) instead of failing with descriptor-arena exhaustion.
- `tests/test_ds41_prefill_safety.cpp`: adds a hermetic production-geometry CPU parity
  test (`RawFixture` + `RawBackend`) with hidden=5120, 136 kept experts, 8 o_groups,
  R=1024, dg=4096, q_lora=1280, real layer-0 tensor geometries. It runs
  `prefill_chunk_ds41` on the raw SOL plan with `VJ_DS41_BATCH_TRUNK=1` and with the
  exact scalar raw replay (`VJ_DS41_BATCH_TRUNK=0`, the FAST_PREFILL=0 decode algebra),
  checking valid router IDs (`0..135`) and bit-exact hidden state across all 3 ranks.
  It also pins the unfused SOL table for `--raw-sol` against promoted overlap defaults
  and relaxes the rank-1 16-head CSA grid assertion (`>= 16*4*256`), matching the
  production 24/16/24 shard.

## MockBackend packet counts on real 40L Recipe-D pack

Pack: `$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d`
Command environment: `VEGAJET_DS41_VERIFY=0 VJ_DS41_FAST_PREFILL=1 VJ_DS41_BATCH_TRUNK=1 VJ_DS41_PREFILL_M=256`
M = 256, 3 ranks, compiled final code (patch applied to current repo in `/tmp/w76_build`):

- **MockBackend packets: 1,070 per rank** (rank 0/1/2 identical)
- **BAR0 AR collectives: 80 per rank** (rank 0/1/2 identical)
- **Zero serial raw fallbacks**: no `raw_wob` / `raw_mega` / `sol_dual` per-token launches.

Note on launch count: the reference RawReplay plan has **383 launches** when
`VJ_DS41_BATCH_TRUNK` is unset (`test_ds41_raw_sol_v2_cpu`: 383 launches,
dual=40 mega=40 down=40 chain=40). The live `VJ_DS41_BATCH_TRUNK=1` lowering
intentionally disables `shard_engram_kv` and elides the 2 sharded `engram_kv_gather`
launches, giving the **381-launch** wide prefill plan on which 1,070/80 is measured.
(For completeness, forcing the sharded-engram 383-launch plan while wide is enabled would
add 512 per-token sharded engram gathers → 2,090/592; live BATCH_TRUNK=1 avoids them.)

Wide-MockBackend histogram (per rank, total 1,070):
| kernel | count |
|---|---|
| `vj_vm_gemm_q4_kernel` | 88 |
| `vj_vm_gemm_w4a8_lds_kernel` | 81 |
| `vj_vm_batch_ar_kernel` | 80 |
| `vj_ds41_hc_post` | 80 |
| `vj_ds41_hc_pre_fused` | 80 |
| `vj_ds41_verify_csa_attn_m` | 80 |
| `vj_ds41_verify_rope_ring_long_m` | 80 |
| `vj_vm_quant_batch_kernel` | 46 |
| `vj_ds41_verify_rms_pair` | 40 |
| `vj_ds41_verify_router_logits` | 40 |
| `vj_ds41_verify_router_top6_136` | 40 |
| `vj_mla_olora_w4_v2` | 40 |
| `vj_prefill_moe_q3_prep/gu8/dn8/dns8/combine` | 40 each |
| `vj_ds41_fp4_row_fast_m` | 32 |
| `vj_prefill_gemm_q8_64x64_kernel` | 19 |
| `vj_ds41_idx_score_m` / `idx_select_fast_m` | 16 each |
| `vj_ds41_pool_m` / `verify_rms` | 4 each |
| `vj_ds41_engram` / `hc_pre` / `gemm_q8` | 2 / 1 / 1 |

Additional probe runs:
- Wide M=5 (`BATCH_TRUNK=1`): 958 packets/rank, 80 BAR0/rank.
- Narrow exact fallback M=256 (`BATCH_TRUNK=0`): 60,252 packets/rank, 10,792 BAR0/rank,
  rc=0 (10,240 raw_wob + 10,240 sol_mega + 10,240 sol_dual + 10,240 sol_chain +
  10,240 sol_csa; no descriptor-arena exhaustion after the 8 MiB legacy staging fix).
- CPU parity fixture (M=2): wide 69 packets, narrow 57 packets; router IDs valid
  (`<136`) and bit-exact hidden for all 3 ranks.

## Verification

On private snapshot build:
- `ninja -C build_cpu vegajet test_ds41_prefill_trunk test_ds41_prefill_safety test_ds41_raw_sol_v2_cpu` — PASS
- `./build_cpu/test_ds41_prefill_safety` — PASS (`raw SOL parity M=2 ... router ids valid (<136) and bit-exact hidden across all ranks`)
- `./build_cpu/test_ds41_prefill_safety --raw-sol <40L pack>` — PASS
- `./build_cpu/test_ds41_prefill_trunk` — PASS (wide1 1,040/1,240 AR etc.)
- `./build_cpu/test_ds41_raw_sol_v2_cpu <40L pack>` — PASS (`SOL: 383 launches ... SOL V2 offline parity OK`)

On a fresh copy of current `/repo` with `fix_decouple_wob_batch.patch` applied
(`/tmp/w76_build`, CPU-only CMake/Ninja):
- `git apply --check` against `/repo` — PASS (rc=0)
- rebuilt `vegajet`, `test_ds41_prefill_trunk`, `test_ds41_prefill_safety`,
  `test_ds41_raw_sol_v2_cpu` — PASS
- `test_ds41_prefill_safety` — PASS
- `test_ds41_prefill_trunk` — PASS
- `test_ds41_prefill_safety --raw-sol <40L pack>` — PASS
- `test_ds41_raw_sol_v2_cpu <40L pack>` — PASS (`383 launches ... SOL V2 offline parity OK`)
