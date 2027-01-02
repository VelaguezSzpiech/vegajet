# W73 — Decouple `VJ_DS41_FAST_PREFILL=1` from the Raw M=1 scalar decode spine

Strictly offline: CPU, C++ compilers and Python only. No `/dev/kfd`, no `gpuq`, no GPU execution, no live
throughput measurement. The shared repo was only read (`git show HEAD:...` at base `df41fc7`); all work,
edits, build artifacts and evidence are staged in
`/srv/dev-bulk/vj-ds41-swarm/w73_pi_prefill_decouple_raw/`.
**No number below is a live MI50 measurement.** The plan/test evidence is CPU/offline; the 104.99 tok/s golden
spine is protected structurally (same 383-launch `TokenPlan`, same bindings, same RawReplay code path), not
re-measured here.

## 0. Bottom line

- **Root cause:** `core/vm_lower_ds41.cpp:412` included `!t.fast_prefill` in `scalar`. Turning fast prefill on
  therefore disabled `raw_wob_ar_overlap`, `raw_sol_v2`, `raw_650`, `raw_mega` and `raw_idx_fuse`, and the
  lowering gates at lines 2072 / 2079 / 2158 / 2483 removed the fused SOL dual, WO-B/mega boundary, attn-chain and
  tail/kv-comp launches. On the 40L Recipe-D pack that turns the scalar raw plan (`383` launches: 40 `sol_dual`,
  40 `raw_mega`, 40 `attn_chain`) into the non-scalar `599`-launch plan, which is the regression from the
  golden 104.99 tok/s Raw M=1 spine to ~68 tok/s.
- **Fix:** `decouple_prefill_raw.patch` (11 files) makes `VJ_DS41_FAST_PREFILL` pure prefill metadata again:
  `scalar` is independent of `fast_prefill`; the scalar raw `TokenPlan` is **byte-for-byte the 383-launch plan**
  whether fast prefill is on or off. At engine setup the prefill path captures the bound operands of the three
  M=1-only fused raw launches and expands them in `prefill_chunk_ds41` into the exact decode kernels per token
  (`vj_ds41_sol_dual` with per-token re-staged HcPreV2 args, `vj_ds41_raw_wob` + `vj_ds41_sol_mega` with
  per-token router table, batched W4A4 `wq_b` + `vj_ds41_rope_ring_fused` for `attn_chain`), while the
  grouped Q3/W4 MoE, Q8/W4 GEMM, batch AR, HC/RMS/CSA/Engram pieces stay on the existing fast-prefill path.
- **Promoted default:** `VJ_DS41_FAST_PREFILL` is now in `apply_ds41_promoted_defaults()`
  (`core/ds41_defaults.hpp`). Zero-flag promoted raw decode with `VEGAJET_DS41_VERIFY=0` keeps the scalar plan;
  verify>=2 (serve default `6`) keeps the existing non-scalar + verify plan and the W71 P2 `keep_prefill` arena
  guard.
- **CED check:** **there is no 20-layer CED / Cross-Layer Encoder-Decoder prefill shortcut in the codebase or the
  pack.** Full 40L config/pack has all layers 0..39 present, no encoder/decoder/CED keys or tensors, and
  `kv_source_layer_ids=[2,8,14,20]` is cross-layer KV-cache sharing (cache owners), not a layer-skip shortcut.
  Details in section 3.

## 1. Audit — why `scalar` was disabled with fast prefill, and what else was gated

### 1.1 `core/vm_lower_ds41.cpp:412`

Before the patch:

```cpp
const bool scalar = !t.fast_prefill && !t.dspark && (!verify || !*verify || !std::strcmp(verify, "0"));
```

`scalar` gates five independent raw-M=1 levers:

| line | lever | effect when `scalar=false` |
|---|---|---|
| 415 | `raw_wob_ar_overlap` | no WO-B BAR0 split/overlap schedule |
| 416 | `raw_sol_v2` | no SOL dual / SOL mega / SOL CSA / SOL chain schedule |
| 417 | `raw_650` | no raw W4A4 strip Wo-B / raw-650 K7 attrs |
| 418 | `raw_mega` | no W4-BF16 router super, no fused HC boundary+router mega packet |
| 419 | `raw_idx_fuse` | no fused raw indexer score+select |
| 420-424 | implied | `raw_mega` forces `router_super`, `fuse_dual_rms_v2`, `fuse_attn_chain`, `hc_mega`, `fuse_wo_q`, `fuse_rope_ring` |

Under promoted defaults + `VEGAJET_DS41_VERIFY=0` the scalar plan has **383 launches** on the 40L pack:
40 `dual_qkv_rms` (`sol_dual`), 40 `hc_boundary_fused` (`raw_mega + sol_mega`), 40 `attn_chain`, 40 `k7_down`.
With `fast_prefill=1` and the old line 412 the same lowering produces the **599-launch** non-SOL plan; the
golden raw M=1 step loses its 383-packet SOL V2 schedule and the RawReplay zero-host template is built for that
scalar schedule (`[ds41-raw-mri]` `zero_host=0` legacy step fallback). Keeping the scalar plan identical is the
only way to preserve the 104.99 tok/s raw spine while fast prefill is on.

### 1.2 The other `!T.fast_prefill` gates

- **`2158` `attn_chain`**: folds `wq_b` W4A4 trunk GEMV + batched RoPE tasks + KV ring write into one M=1-only
  `vj_ds41_attn_chain` (or `vj_ds41_sol_chain`) launch. In a prefill plan that launch cannot batch `wq_b` across
  M tokens, so lowering disabled it and emitted separate `trunk_gemv` + `csa_rope_ring_fused` launches.
- **`2483` `raw_mega` folding**: folds `[Attn wo_b] + [HC boundary + router Super]` into one resident launch
  (`raw_wob_mega` / `sol_mega`, 368/272 B args). The fused `FusedArgs` (368 B) is larger than
  `BatchDispatch::kernarg` (288 B) and its embedded projection/router tables are M=1, so prefill could not run
  it directly. It was disabled when fast prefill was on.
- **`2072` `tail_fuse` / `2079` `kv_comp_fuse`**: opt-in raw tails (`csa_index_front` + `csa_index_tail`,
  `kv_comp_fused`). They are not in promoted defaults; the fast-prefill plan validator still fail-closes on their
  tags (`kTagCsaIndexFront/Tail`/`kv_comp_fused` are intentionally not in `kOkTags`), so if explicitly combined
  with fast prefill they keep the validated serial prefill rather than mis-dispatching. Removing the decode-side
  `!fast_prefill` gate keeps the scalar raw plan for them too.
- **`2747-2790` fast-prefill metadata**: annotates launches with `fast_prefill_q8`, `fast_prefill_mla`,
  `fast_prefill_moe_q3` and MoE attrs. It is pure metadata. Audit note: in `df41fc7` `fast_prefill_mla` is emitted
  by lowering but there is no call site consuming it in `prefill_chunk_ds41` (the same integration gap was noted
  by the independent W74 prefill audit); this patch does not pretend Flash-MLA is wired and keeps the existing
  per-token CSA attention behavior. The Q8/W4 GEMM, grouped Q3/W4 MoE and batch AR paths are live.

## 2. Patch design (`decouple_prefill_raw.patch`)

Files changed (11): `core/vm_lower_ds41.cpp`, `core/ds41_defaults.hpp`, `core/vm_ds41_dispatch.hpp/.cpp`,
`core/vm_engine.hpp/.cpp`, and 5 small test updates.

### 2.1 Lowering / defaults (`core/vm_lower_ds41.cpp`, `core/ds41_defaults.hpp`)

- `scalar` no longer depends on `t.fast_prefill`.
- Removed `!T.fast_prefill` from the `tail_fuse`, `kv_comp_fuse`, `attn_chain` and `raw_mega` lowering gates.
- Added `VJ_DS41_FAST_PREFILL` to `apply_ds41_promoted_defaults()` (overwrite=0, explicit `=0` still opts out).

Result: for `VJ_DS41_FAST_PREFILL=0` vs `=1` under promoted defaults + `VEGAJET_DS41_VERIFY=0`, the
`TokenPlan` launch count, order, kernels, tags, ops, io, roles, flags and activation layouts are **identical**
(383 launches; only the additional fast-prefill metadata attrs differ). The M=1 decode path (`step()`,
`RawReplay`, `VJ_AQL_RAW_BAR0_AGENT`, `SKIP_IDX_SHORT`, zero-host replay) is untouched.

### 2.2 Engine setup / prefill walker (`core/vm_engine.hpp/.cpp`, `core/vm_ds41_dispatch.*`)

**Bind-time capture (`setup_replica`):** only when `plan_.fast_prefill && ds41_fast_prefill_on()`. The existing
scalar packers already build the component arguments; the patch saves copies (per `RankState`) without changing
any decode launch, arg table, epoch mirror or BAR0 metadata:

- `sol_dual`: one component = the exact `vj_ds41_sol_dual[_bf16]` kernel with its 160 B `DualQkvRmsArgs`; the
  embedded 152 B `vj_ds41_hc_pre_v2` args (`g.reserved`) are re-staged per token in the chunk descriptor arena so
  every token gets its own batch-arena pointers. Arithmetic is bit-identical to M=1 decode because it is the same
  kernel and same bound operands.
- `attn_chain`: two components obtained from `pack_attn_chain` now optionally returning the already-built
  sub-dispatches: (1) the isolated `wq_b` W4A4 `TrunkGemvBArgs`, emitted once through the existing batched
  `vj_vm_gemm_q4_kernel` (M tokens, same layout as the scalar prefill `trunk_gemv` path); (2) the
  `vj_ds41_rope_ring_fused` dispatch per token with its position patches shifted by
  `offsetof(AttnChainArgs, ring)`.
- `raw_mega`: the scalar 272 B `vj_ds41_sol_mega` (`HcBoundaryArgs` + router pointer) preserved as a component,
  with a per-token re-staged 64 B `vj_ds41_router_super::Args` table at `router` offset 256; its
  `bar0_tiles=40`, `epoch` word at offset 236 and shared AR epoch schedule use the original launch's epoch
  mirror. Its 368 B fused `FusedArgs` template is no longer dispatched by prefill (accepted by validation only
  because a split exists).
- **Skipped WO-B producer** (`wob_overlap` + `wob_fuse`): the decode plan folds this launch into the next
  `sol_mega` receiver (no standalone entry). The patch saves its pre-conversion 64 B `vj_ds41_raw_wob` dispatch
  (`consume_standalone=false`) and prefill emits it per token before the receiver, writing the per-token `mo`
  partial that `vj_ds41_sol_mega` reduces.
- **W71 fixes carried in the same patch** (required for the promoted `K7_FUSE_Q=1` plan to actually run grouped
  MoE in prefill, which was the W71 finding): `ds41_k7_fused_pair()` recognition in validation and the prefill
  walk, FP16-wire flag on the grouped-MoE batch AR (`k7_wire`, matching `k7_down` `k7_wire_reduce3`), and the
  `keep_prefill` arena guard so a verify-probe fallback does not disarm a validated fast-prefill arena.
- `kOkTags` also accepts standalone `router_onepass` / `router_super` (generic per-token fallback).
- Validation rejects a scalar fused launch that lacks its split metadata, fails closed to serial prefill, and
  validates every split part's kernel object, kernarg size and router-table bounds.

**Prefill expansion (`prefill_chunk_ds41`):**

- Generic `emit_standalone` intercepts a split launch: `only_token == -2` emits batch-only parts (used once
  before the ring/attention interleave token loop), `only_token >= 0` emits only the per-token parts for that
  token, `-1` emits both. Every component gets `translate_args` per-token rebasing (using the original launch's
  bound value spans), `rebase_tok_state`, the original position patches (with the attn-chain ring offset
  removed), per-token router/HC table staging, and shared BAR0 epoch patching where the component owns the AR.
- A split entry with `consume_standalone=false` (the folded WO-B producer) is handled before the normal
  standalone index lookup, so no plan launch is dropped or double-consumed.
- The K7 fused-quant pair (`k7_gu[fuse_q] -> k7_down`) now takes the grouped-MoE branch (`emit_grouped_moe(...,
  k7_wire=true)`) instead of per-token `k7_gu/k7_down`; `k7_hc_post` stays per-token as in the existing path.
- The ring/attention token-major group emits the batched `wq_b` part once before its per-token loop; the rest of
  the existing fast-prefill machinery (Q8/W4 GEMM, grouped Q3/W4 MoE, batch AR, wo_a MT8, HC/RMS/Engram glue)
  is unchanged.

### 2.3 Why M=1 decode has zero regression

- Decode uses the same `plan_` objects, same scalar 383 launches, same `standalone_args`/`kernarg_host`/BAR0
  metadata and same `RawReplay` setup; the new split map is only read by `prefill_chunk_ds41` and is not touched
  by `step()` / `run_token_program()`.
- `want_prefill_split` is off when fast prefill is off (no setup work / no memory).
- With fast prefill on, the extra `ds41_prefill_split` templates are small host copies (per-layer ~1 KB) used
  only by prefill; decode dispatch order and packet count are unchanged.
- The promoted default only adds `VJ_DS41_FAST_PREFILL=1` (overwrite=0), so explicit `=0` opts out and
  verify>=2 serve defaults keep the existing verify plan.

## 3. CED / 20-layer shortcut audit (codebase + pack)

**Finding: no CED (Cross-Layer/Context Encoder-Decoder) prefill shortcut exists in the codebase or the
DeepSeek-V4.1-Flash-1214 pack.**

Evidence:

1. **Config (`config.json`, both full 40L pack and `packs/ds41-twin2`):**
   - `text_config.num_hidden_layers = 40`, `num_nextn_predict_layers = 3`.
   - `compress_ratios` has 43 entries: `[0, 0]`, then **18 × 2** for layers 2..19, then **20 × 1** for layers
     20..39, then `[0, 0, 0]` for the 3 DSpark MTP layers.
   - `kv_source_layer_ids = [2, 8, 14, 20]`; `index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]`;
     `candidate_source_layer_id = 20`; `engram_layer_ids = [1, 14]`.
   - No `encoder`, `decoder`, `CED`, `early_exit`, `skip_layers`, `encoder_layers` or `decoder_layers` keys.
2. **Pack (`$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d/pack.json` + `pack.idx`):**
   - `model.n_layer = 40`; `structure.layers` has 40 entries; `prune.layers` contains `[0..39]`.
   - `pack.idx` contains tensor names for every backbone layer `0..39` (40 distinct ids, min 0 max 39) and
     `mtp.0/1/2`; no `encoder`/`decoder`/`ced` names.
3. **Codebase:**
   - `core/vm_lower_ds41.cpp::load_ds41_spec` reads only the listed config keys (`num_hidden_layers`,
     `compress_ratios`, `kv_source_layer_ids`, `index_source_layer_ids`, `engram_layer_ids`, etc.) and builds one
     `Ds41LayerSpec` shell per selected id in `selection_backbone`; `parse_list("all", 40)` selects all 40 layers.
   - `kv_source_layer_ids` is used only in the attention compressor/index builder: for `ratio > 0` layers
     `kv_src = last_le(kv_source_layers, L.id)` (layers 2..7 share layer 2's compressed-KV cache; 8..13 share 8;
     14..19 share 14; 20..39 share 20's ratio-1 cache). `index_source_layer_ids` does the same for the indexer
     selection cache. This is cross-layer **KV/index cache reuse**, not a layer-execution shortcut: every layer
     0..39 still runs its own attention, MoE, HC and residual updates in `lower_ds41`.
   - `core/vj_ds41_day1_guards.hpp::validate` requires `n_layers == 40`, `n_mtp_layers == 3`, ratios in {0,1,2}
     and a valid `(ratio, kv/index source)` combination for every layer; it has no early-exit / half-depth / CED
     mode.
   - The only early-exit logic found is generic speculative-decoding confidence cut in `core/spec_decode.*`,
     unrelated to model layers/prefill. The 20-vs-20 split in `compress_ratios` is a KV-compression regime
     (ratio 2 vs ratio 1), not an encoder/decoder split; skipping layers 20..39 is not supported and would be
     numerically invalid.

## 4. Verification (offline, staged copy only)

All logs are in this directory. Base = repo `HEAD` `df41fc7a4126dfd6ebb8e08fce09f70786cbd05a`; staged copy is
`staged_repo/` with the patch applied.

| Check | Result | Evidence |
|---|---|---|
| Patch applies cleanly to clean `df41fc7` (`patch -p1 --dry-run`, then apply) | PASS; all 11 files identical to staged copy | `patch_dryrun.log`, `patch_apply.log` |
| CPU-only CMake configure + build of `test_ds41_prefill_safety`, `test_vm_lower_ds41`, `test_ds41_defaults`, `test_ds41_bringup_units`, `test_ds41_raw_wob_ar_overlap_cpu`, `test_ds41_raw_sol_v2_cpu`, `test_ds41_40l_vram_fit` | PASS (no new warnings; pre-existing warnings only) | `build_final1.log` |
| Build full `vegajet` CLI (includes `cli/bench.cpp`, `cli/serve_cmd.cpp`) | PASS (`BUILD_CLI 10.47 s`) | `build_vegajet.log` |
| 40L pack plan parity: `VJ_DS41_FAST_PREFILL=0` vs `=1`, promoted defaults, `VEGAJET_DS41_VERIFY=0` | **383 launches both**; identical kernel/layer/tag/ops/io/roles/flags/layout; 40 `sol_dual`, 40 `raw_mega`, 40 `attn_chain` | `candD_rawprefill40c.log` (temp harness on full pack) |
| 40L pack 2-layer Mock structural prefill (`M=5`, raw scalar plan + fast prefill, `upload_weights=true`, discard large payloads) | PASS: prefill armed; `splits/rank=8` (4/layer); 9 chunks, max 43 packets, 261 dispatches, 6 BAR0 ARs; epoch/BAR0 preflight clean | `candD_rawprefill40c.log` |
| Synthetic DS4.1 M=16 + tail M=5 vs serial M=1 (`test_ds41_prefill_safety`) | PASS; 21 tokens max abs diff 0 (bit-exact); 163 max packets; decode epoch continuation clean | `final_synth.log` |
| `test_ds41_defaults` (promoted defaults + serve defaults) | PASS | `final_test_ds41_defaults.log` |
| `test_ds41_bringup_units` (incl. FAST_PREFILL no longer disables raw scalar levers) | OK | `final_test_ds41_bringup_units.log` |
| `test_ds41_raw_wob_ar_overlap_cpu` | OK | `final_test_ds41_raw_wob_ar_overlap_cpu.log` |
| `test_ds41_raw_sol_v2_cpu <full 40L pack>` | PASS: `SOL: 383 launches ... dual=40 pre=0 mega=40 down=40 chain=40` (with FAST_PREFILL=1) | `final_raw_sol_plan.log` |
| 40L M12 VRAM fit (`VJ_FIT_M12=1`, promoted defaults incl. FAST_PREFILL=1) | PASS: worst rank 28.234 GiB of 30.5 GiB (2320 MiB free), scratch/alias checks pass | `final_m12_fit.log` |
| `test_vm_lower_ds41` (no fixture present) | skipped rc 77 (no fixture); lowering exercised via 40L plan tests above | `final_lower.log` |

Test-side updates in the patch are limited to the behavior intentionally changed by this decoupling:
`test_ds41_defaults` (FAST_PREFILL promoted default=1), `test_ds41_bringup_units` and
`test_ds41_raw_wob_ar_overlap_cpu` (fast prefill no longer disables scalar raw levers),
`test_ds41_raw_sol_v2_cpu` (current 383-launch promoted plan and FAST_PREFILL=1 invariant),
`test_ds41_prefill_safety` (partial-last-tile AR assertion matching the kernel's `ar_tiles<=64` bound, and
serve `--dry-run` report `fast_prefill=1`).

## 5. Not verified / caveats

- No GPU execution or tok/s measurement: 104.99 tok/s is not re-run here. The claim is structural: the scalar
  raw `TokenPlan` is identical with fast prefill on/off, decode dispatch/binding code is unchanged, and the
  offline tests confirm prefill expansion does not alter decode setup/epoch continuation.
- The W71 `k7_hc_post` n=M batch optimization was not carried; `k7_hc_post` stays per-token (correct, slightly
  more prefill packets). Flash-MLA dispatch remains unwired in `df41fc7` (existing behavior preserved).
- Opt-in `SHARD_ENGRAM_AND_TAIL=1` / `KV_COMP_FUSE=1` plans combined with fast prefill still fail-closed to
  serial prefill in the plan validator (their tags are not in `kOkTags`), though decode keeps the fused raw plan.
- `VJ_DS41_PREFILL_M` remains the df41fc7 `2..64` env cap with default `8`; W72's M=256 selector is a separate
  staged lane, not required for this decoupling.
