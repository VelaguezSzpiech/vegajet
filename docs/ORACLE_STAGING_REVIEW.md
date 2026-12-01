<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Oracle Staging Review (`DEC-001`)

Branch: `lane/oracle/oracle-staging`  
Target frozen file: `models/ornith/ornith_gpu.cpp`  
Previous frozen SHA-256 (`tools/oracle_freeze.sha256`): `e99785e6a2ee1c6b59328c8e060435037ba0b7518e726c03e4bfe715bdbcb596`  
New staged SHA-256: `d65a6aab6f92cbdd8fb0ad98cf452f5b25c855a49b43edfc8688886646ceba5c`  

> [!IMPORTANT]
> `tools/oracle_freeze.sha256` has deliberately NOT been modified on this staging branch per `docs/plan/ORNITH_ORACLE.md`.
> When no opt-in flags or environment variables are set, all four staged feature hooks (`VJ-206`, `VJ-204`, `VJ-302`, `VJ-303`) are strictly off and execute zero extra dispatches or synchronization.

## 1. Root Cause Analysis of J1 / `FATAL at :4817`

Line `4817` in the baseline `models/ornith/ornith_gpu.cpp` is the terminal synchronization gate of `step_batch()`:

```cpp
        st_mark(kStVocab, -1);
        last_dispatches = disp;

        VJ_CHECK(submit_all() && wait_all());
```

Because `step_batch()` enqueues all layer and vocab dispatches asynchronously and only drains GPU queues at line `4817`, any out-of-bounds GPU VA read/write, null device pointer dereference, or completion hang inside `step_batch()` surfaces as `submit_all() && wait_all()` returning `false` at `VJ_CHECK` (`models/ornith/ornith_gpu.cpp:4817`). Auditing `step_batch()` and its `--dump-logits` / Split-KV / MoE callers revealed five concrete unguarded fault paths:

1. **Missing `step_batch()` entry bounds guards (baseline lines `3104-3108`, `3177`, `4787-4791`, `4893`):**
   - `M == 0u`: `last_tok_only_vocab ? (M - 1u) : ...` at lines `4790-4791` and `preds[last_tok_only_vocab ? (M - 1u) : m]` at line `4893` underflow `M - 1u` to `UINT32_MAX` (`4294967295ULL`).
   - `M > max_batch` or `M > 1024u`: `io_toks_host` (`io_buf + 0`) is only `4096` bytes (`1024 * sizeof(int32_t)`) before `io_arg_val_host[0]` at `+4096` (baseline line `2347`), and per-GPU `S[g]` scratch buffers (`h_va`, `x_norm_va`, `x_q8_va`, `x_ds_va`, `partial_va`, `gdn_qkv_gab_va`, etc., baseline lines `2432-2492`) are allocated for `max_batch = std::max<uint32_t>(128u, opt.prefill_chunk)` rows.
   - `!batch_rows && pos0 + M > opt.max_ctx`: `attn_k_cache_va` / `attn_v_cache_va` (baseline lines `2541-2542`) only allocate `opt.max_ctx` rows.
   - `use_ring && (M > kMaxSpecBatch || raw_only_vram)` and `voc_m > kMaxSpecBatch`: ring buffers and `io_arg_val_va[g]` / `io_arg_id_va[g]` only hold `kMaxSpecBatch = 16` rows, and `gdn_ssm_ring_va` allocates only 1 slot when `raw_only_vram` is true (baseline line `2511`).
2. **Unchunked `--dump-logits` prefill call (J1 step, baseline lines `7128-7135`):**
   - Baseline line `7132` passed the entire `pr` vector (`256` built-in tokens, or arbitrary prompt length) in a single `step_batch(pr, 0u, false, false, true)` call without checking `std::min(max_batch, 1024u)` or empty prompts (`M_pr == 0`), overflowing `S[g]` when `max_batch == 128` (e.g. `--prefill-chunk 128`) or overflowing `io_toks_host` when `M_pr > 1024`.
3. **Uncapped Split-KV chunk count (`skv_nc > 60` / `n_chunks > 60`, baseline lines `3990-3996`, `4177-4200`):**
   - `spec_fl_part_o_va` and `spec_fl_part_ml_va` (baseline lines `2536-2537`) allocate at most `60` Split-KV chunks and `kMaxSpecBatch` (`16`) rows. When `pos0 + M > 15360` (reachable under default `--ctx 32768`), `skv_cl = 256` gives `skv_nc > 60`, writing out-of-bounds in `flash_skv_p1` / `spec_flash_part`.
4. **In-place Gate+Up `w_gu_iq2s_va == 0u` / Q3 fallback hazards (baseline lines `3470-3476`, `3663`, `4528-4569`, `4633-4659`):**
   - When `promoted_in_place` is true (`w_gu_iq2s_va == 0u`), `use_m1_super` could launch `m1_moe_super` with `w_gu_iq2s == 0ULL` if `VEGAJET_SUPER_WGS != 240` or `VEGAJET_MOE_Q3_FAST=0`, and prefill/verify MoE paths could fall through to IQ2_S kernels or mis-select `moe_gu_d8` on a `2304`-stride Q3 layout.
5. **Silent failure at `:4817`:**
   - Added explicit step parameter diagnostics (`M`, `pos0`, `N`, `disp`, `use_wy`, `use_ring`, `batch_rows`, `compute_logits`, `voc_m`, `m1_super`, `m1_mega`) to `stderr` whenever `submit_all() && wait_all()` fails before `VJ_CHECK` aborts.

## 2. Line-by-Line Summary of Edits in `models/ornith/ornith_gpu.cpp`

| Baseline Lines | Staged Lines | Item | Description |
|---|---|---|---|
| `44-47` | `44-49` | `VJ-302` / `VJ-303` | Include `core/spec_suffix_wire.hpp` and `core/slim_spec_config.hpp`. |
| `96-97` | `98-103` | `VJ-302` | Add file-local `ServeVerifySlotFn` + `g_tls_verify_slot_sink` so `OrnithLiveEngine` registers its speculative verify slot hook without modifying `ornith_gpu.hpp`. |
| `994-996` | `1000-1017` | `VJ-206` / `VJ-204` | Parse default-off `VJ_AUTOCUT_P` (`0..90`, error on out-of-range/non-numeric) and `VEGAJET_TRACE_DIR` (`trace_on = !trace_dir.empty()`). |
| `1657-1660` | `1678-1690` | `VJ-206` | Compute `autocut_cut_k` (capped at `hp.n_expert - hp.n_expert_used`) and per-layer mask vectors `autocut_masked[48]` (empty when off). |
| `1778-1779` | `1807-1827` | `VJ-206` | When `autocut_cut_k > 0u`, rank `blk.il.ffn_gate_inp.weight` rows by ascending L2 norm on host and populate `autocut_masked[il]`. |
| `2047-2048` | `2095-2100` | `VJ-206` | Log active AutoCut mask count once at load time when `autocut_cut_k > 0u`. |
| `3103-3108` | `3155-3176` | `:4817` fix / `VJ-204` | Initialize `trace_step_idx` and add `step_batch` entry `VJ_CHECK` bounds (`0 < M <= min(max_batch, 1024)`, `use_ring` limits, `pos0 + M <= max_ctx`, `voc_m <= kMaxSpecBatch`). |
| `3200-3201` | `3265-3295` | `VJ-204` | Under `trace_on`, create `step_XXXX/`, sync, dump `toks.bin`, `h_in.bin`, and `l00_x_in_norm.bin` on rank 0. |
| `3470-3486` | `3561-3597` | `:4817` fix / `VJ-204` / `VJ-206` | Verify `w_gu_iq2s_va == 0u` layers have Q3 super preconditions before enabling `use_m1_super`, and gate `use_m1_super` / `ring_super_order` off when `trace_on` or `autocut_cut_k > 0u`. |
| `3763-3781` | `3876-3908` | Golden cleanup / `VJ-204` | Replace `6144ULL`, `32ULL`, `128ULL`, `272ULL` in `golden_cap_on` with `gdn_conv_dim[0]`, `gdn_nv[0]`, `hp.ssm_state`, `gqa_nkv[0]`; add `trace_on` GDN pre-state dump. |
| `3995-3996`, `4177-4181` | `4119-4123`, `4304-4310` | `:4817` fix | Cap Split-KV (`use_auto_splitkv` and `opt.spec_flash`) at `<= 60` chunks and `M <= kMaxSpecBatch` to match `spec_fl_part_*` allocations. |
| `4229-4245` | `4358-4411` | Golden cleanup / `VJ-204` / `VJ-206` | Guard `golden_cap_on` extents with `std::max` against live `gdn_*[0]` / `gqa_*[0]` dimensions; add `trace_on` post-mixer dump; gate `fuse_front` off when `trace_on` or `autocut_cut_k > 0u`. |
| `4272-4273` | `4436-4445` | `VJ-204` | Dump `lXX_h_mid.bin` and `lXX_post_attn_norm.bin` after post-mixer AllReduce when `trace_on`. |
| `4439-4440` | `4610-4626` | `VJ-206` | When `autocut_cut_k > 0u`, drain rank `g`, mask pruned experts in `S[g].router_log_va` with `-1e9f`, and upload before `moe_rtr_top8`. |
| `4528-4569`, `4633` | `4712-4760`, `4824-4829` | `:4817` fix | Require matching `moe_gu_q3` vs `moe_gu_d8` kernel for stride `2304`, and `VJ_CHECK(lw.w_gu_iq2s_va != 0u)` before every IQ2_S Gate+Up dispatch. |
| `4750-4765` | `4946-4983` | Golden cleanup / `VJ-204` | Use `hp.n_expert` in golden MoE logit dump; dump `moe_top_ids`, `moe_top_w`, `moe_partial`, `h_out`, and next layer `x_in_norm` when `trace_on`. |
| `4817` | `5029-5040` | `:4817` fix | Print `step_batch` diagnostic parameters on `submit_all() && wait_all()` failure before `VJ_CHECK`. |
| `4895-4897` | `5117-5135` | `VJ-204` | Write `step_manifest.txt` at end of `step_batch` when `trace_on`. |
| `6206-6282` | `6442-6525` | Golden cleanup | Replace hardcoded weight/manifest counts (`6144`, `32`, `128`, `256`, `256` head dim, `64` rope dim) with `hp.*`, `gdn_*[0]`, and `gqa_hd` / `gqa_rd`. |
| `7128-7135` | `7369-7393` | `:4817` fix (J1) | Validate non-empty `M_pr <= opt.max_ctx`, chunk `--dump-logits` prefill in steps of `min(max_batch, 1024u)`, and compute `xq_off`/`xd_off` from `last_m - 1u`. |
| `8094-8144` | `8351-8627` | `VJ-302` / `VJ-303` | Register multi-slot `verify_slot` via `g_tls_verify_slot_sink`; add default-off `VJ_SPEC` (`suffix`, `auto`, `slimspec`) speculative loop in `serve_hook` reading target `S[0].h_va` hidden states for `SlimDrafter`. |
| `9466-9611` | `9950-10192` | `VJ-302` | Handle `w.decode && (w.n_draft > 0u || w.tokens.size() != 1u)` in `OrnithLiveEngine` using `step_spec_slots()` + `verify_slot_fn_`, preserving `SlotBatchEngine::step` verbatim when `n_draft == 0`. |

Associated doc sync: `release/docs/CLI_REFERENCE.md` documents `VJ_AUTOCUT_P` and `VEGAJET_TRACE_DIR` so `tests/test_cli_reference.py` stays exact.

## 3. Owner Approval & Freeze Update Command

After inspecting the diff and validating on the rig, run the following exact command from the repository root to update `tools/oracle_freeze.sha256`:

```sh
sha256sum models/ornith/ornith_gpu.cpp > tools/oracle_freeze.sha256 && python3 -B tools/check_oracle_freeze.py
```

Expected digest in `tools/oracle_freeze.sha256`:

```text
d65a6aab6f92cbdd8fb0ad98cf452f5b25c855a49b43edfc8688886646ceba5c  models/ornith/ornith_gpu.cpp
```
