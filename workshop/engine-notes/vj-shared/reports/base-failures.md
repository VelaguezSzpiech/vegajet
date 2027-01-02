# 44 failing CPU tests at de084e9b, by cause

Patch: base-fixes.patch (11 files, `git apply` from the source root). Tested on a full CPU build of a patched copy:
make OK, ctest 647 run, **28 fail** (baseline 44 = 41 failed + 3 not run). No test that passed before fails now.

"Old scan" below = experiment only (not in the patch): relocation in ds41_single_token_step put back to the
pre-04e377bb "scan every 8-byte word".

## 1. Real bug: batched verify refused when DSpark is not straight (6) - FIXED
test_ds41_dspark_e2e, _ultra_v2_bind, _ultra_v3_bind, _markov_conf, _shortlist_e2e, test_spec_sampled_verify_dspark_bind
Message: `keeps serial verify: unsupported DS41 row layout: mtp_draft_embed`. The load probe (core/vm_engine.cpp ~13008)
skipped draft_only launches only with dspark_straight; the verify walk skips all of them. The allowlist added by
04e377bb has no mtp_draft_embed, so batched verify was silently switched off. Patch: probe skips all draft_only.
All 39 dspark/hsaco tests pass. Same code in the hy41-flash and m5n forks (token_fields identical; probe line not diffed).
CPU mock proof only: not run on cards.

## 2. Out of date: test mocks use launch tags / arg layouts the typed allowlist rejects (22) - NOT FIXED
`unsupported DS41 row layout: <tag>` from core/ds41_dispatch_hot.cpp token_fields() (04e377bb, 2026-12-20; it changed
only test_ds41_slot_worker_cpu). Invented tags: test_handoff, opaque, test_body, producer, causal. Real tags with
8-byte placeholder args: csa_select, mtp_seed_norm; also k7_q2, ring_write.
Pass with old scan (rerun individually): verify_vs_m1_parity, verify_micro_batch, fast_verify, verify_schedule_collision,
verify_batch_boundary, verify_ar_post_split, verify_template_cache, verify_down_v3, verify_host_fast, verify_host_zero,
prompt_seed_batch_cpu, verify_zero_host_cpu (also needs the epoch change in the patch).
Same binary and message, flags not rerun under old scan: verify_prebaked_272b, gu_woa_v3, gu_v4, gu_v5, gu_v6, gu_compact.
A SECOND failure remains behind the first (unresolved, could be real):
- verify_batch_attn: line 796 expects template_hits=120 / builds=120
- verify_prewarm: line 765 expected hit pattern differs
- verify_hc_super_cpu, verify_hc_idx_batch: ar_post_split.cpp:500, cached replay != reference schedule
Fix needs the mocks rewritten with real kernarg layouts.

## 3. Out of date, other (7)
Fixed:
- test_hsaco_manifest: 272 ds41_step0 objects, test pins 271 (de084e9b added vj_ds41_fitq_shared_gu_retile).
- test_ds41_slot_runtime_cpu: mailbox bound raised 64 -> 4096 on purpose (aa829f58).
- test_ds41_batch_engram_gather_cpu: epochs no longer wrap, fail closed at 2^29 (54497f24). Test now also asserts refusal.
- test_serve_sse_contract: server sends `"usage":null` on every chunk (466b4431, OpenAI behaviour); test counted the key.
- test_hsaco_gate: 23 lines in hsaco_gates.txt had a "waiver" 40 below the stream limit 48; it was never enforced as a
  tighter limit (<=48 passes, >48 fails), so removing it keeps pass/fail identical.
Not fixed:
- test_offline_ref_hy4_tp3: asserts TP split gaps G1/G2 that no longer exist (likely 95bac811; not bisected).
  Updating it needs the expected ranges written out.
- test_cli_reference: CLI doc is far behind the code (e.g. --arena-gib undocumented), and its scanner can't read
  53 `getenv(variable)` sites.

## 4. Build bugs, "Not Run" (3) - FIXED
- test_universal_serve_e2e, test_universal_e2e: vegajet_core calls bringup::build_executor from vegajet_models; link order.
  serve_e2e now passes. **universal_e2e now builds and FAILS** (G1 probe replica not batch_eligible, embedded MTP drafter
  not built, replicated_mixer audit record): newly visible, not analysed.
- test_ds41_router_super_cpu: function pointer drops a default argument. Passes.

## 5. Environment (3)
- test_model_blueprints: needs TMPDIR set. Fixed in CMake; passes.
- test_packaging_setup_wizard (timeout): runs `vegajet doctor --fix` from PATH; ~/.local/bin/vegajet here is a Hermes
  profile alias that bootstraps a venv (~18 s, network) per case. Test now uses PATH=/usr/bin:/bin: 22 pass in 2 s.
- test_ds41_prefill_parity: missing vj_prefill_gemm_q8.hsaco, vj_mla_flash_prefill.hsaco,
  vj_prefill_moe_q3_grouped.hsaco (43 other checks pass). Built by tools/build_ds41_prefill_suite.sh (needs ROCm).
  Not found in the build dirs I checked.

## 6. Real or probably real, not fixed (2)
- test_vm_layer_program: host opcode table != kernel source. vj_vm_ffn_iq_block does not dispatch ResidualAddF32 /
  ActMulF32 although the host says it does; core/vm_lower_hy4.cpp:253 can emit ResidualAddF32 into it with
  VEGAJET_INLINE_MOE_IQ + shared expert (opt-in; from reading the code, not run). attn/qsa: kernel handles GemvQ4A8,
  host table lacks it (harmless direction).
- test_vm_lower_bailingmoe3: "dense W4 fuses the same launches as Q8" (tp 1 and 3): plans differ; launch counts agree.
  Cause not found.

## 7. Flaky (1)
- test_ds41_engram_async_split_cpu: layer_rows() false + io_errors in the baseline run; passed 5x alone, 48x four at a
  time, and in the patched full run. Load-dependent, cause unknown.

## Round two
Patch: base-fixes-2.patch (on top of base-fixes.patch). CPU only, nothing was run on cards.
Full build + ctest: 650 tests, only `test_cli_reference` still fails (test_ds41_verify_batch_attn was fixed after that run
and passed on its own, rc 0, about 3 min). Tests needing model data skip.

### Product code (real bugs)
- **universal_e2e G1 / MTP drafter** - core/vm_engine.cpp ~11552. ae1a154c excluded the head from the body only for DS41
  tags, so every other plan kept ReduceArgmax in the body: batch_eligible=0 (no batched prefill/verify, no embedded MTP
  drafter). Non-DS41 plans again exclude the final layer<0 launch; DS41 unchanged. This switches those paths back on for
  qwen4exp-type plans (and moves hy4/ling body_op_end back before the head): **needs a card check**.
- **universal_e2e live audit** - core/vm_engine.cpp ~2766. Tensors kept whole by plan.replicated_roles never asked the
  split policy, so the live audit omitted the hc / KV-latent / Engram replicated_mixer findings that write_static() has.
  Record only; placement unchanged.
- **vm_layer_program** - core/vm_layer_program.cpp. vj_vm_ffn_iq_block has no ResidualAddF32 / ActMulF32 case; removed from
  the host table, so lowering refuses (VEGAJET_INLINE_MOE_IQ plans no longer build; before, status-bit-0 at run time by
  code reading). attn / qsa kernels do run GemvQ4A8 (VJ_VM_GQA_OPS); added to the host table to match the source.

### Tests that were out of date
| test(s) | cause | change; property kept |
|---|---|---|
| 22 ds41 verify mocks | 04e377bb typed row allowlist rejects invented tags / 4-8 byte blocks | real tags, blocks sized to the ABI, pointers at declared words; same rebasing assertions (down_v3 now also checks eas/easum) |
| hc_super, hc_idx_batch | ce7d2e11: HOST_FAST sizes the CSA score grid for the 256-position bucket | score packets must have exactly the full-capacity grid on the cached side and a smaller exact one on the other; all else byte-equal |
| verify_prewarm, verify_batch_attn (hit patterns) | same commit: score_end is in the template key | a new bucket is now a miss; added a second position per bucket that must hit |
| vm_lower_bailingmoe3 | dense W4 also switches MLA to straight W4 kernels by default | compare with VJ_LING_W4_MLA_STRAIGHT=0; launch-count checks still use the default |
| offline_ref_hy4_tp3 | split policy closed gaps G1 (kv_lora rows) and G2 (per-layer q_heads) (0e74636a) | assert the exact whole-head ranges; gap inventory is now exactly G3 |
| prefill_parity | .hsaco need ROCm | exit 77 (SKIP) only when all 43 numeric checks pass and objects are missing |

### Still failing
- test_cli_reference: ~300 doc/code drifts plus 53 getenv(variable) sites; it needs the CLI reference written, not a test edit.

### Not sure
- Prewarm covers only the buckets of positions < 256, 256 and 512; each later bucket now builds its template once on
  first use (ce7d2e11 side effect). Not changed.
