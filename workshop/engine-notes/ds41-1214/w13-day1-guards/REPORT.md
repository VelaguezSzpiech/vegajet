# w13 Day-1 guards: Checklist Item 3 + L5, L6, L10, L12 (DS41-1214)

Offline CPU verification only. No GPU, no `/dev/kfd`, no gpuq, no rocm-smi, no live-tree edits.
Builds used `g++ 13.3` and `clang++` (host mode, `-ffp-contract=off -Wall -Wextra -Werror`). `hipcc` was not invoked.
Reads were from the read-only references: `PREEMPTIVE_OPT_CHECKLIST.md`, `model.py`, `config.json`, `vm_engine.cpp`.

## Files

| File | Purpose |
|---|---|
| `vj_rope_complex_yarn.hpp` | Header-only adjacent-pair complex RoPE + YaRN (L10). Host and HIP-callable (`VJ_ROPE_HD`). |
| `rope_parity_driver.cpp` | stdin/stdout driver that calls the header, used by the Python test. |
| `test_rope_parity.py` | Parity test against a float32 numpy mirror of `model.py`. Run with `python3 -I`. |
| `vj_ds41_day1_guards.hpp` | AR tile plan and rx check (L5/L6), straight-path coverage (Item 3), config validator (L12). |
| `test_day1_guards.cpp` | Test for the guards header. Parses `config.json` directly, with negative controls. |
| `build/rope_parity_output.txt`, `build/day1_guards_output.txt` | Saved test output. |

## Test results

### RoPE parity (`test_rope_parity.py`): ALL PASS

```
== config / model.py drift check        (7 config keys + 2 model.py source lines: OK)
== torch cross-check: SKIP              (torch not installed; reference = float32 numpy mirror)
== case: sliding L0-1 (base 10000, no YaRN)
  inv_freq relL2      = 0.000e+00
  forward relL2       = 1.059e-08   (threshold 1e-06)
  inverse(fwd) vs x   = 2.252e-08
  inverse vs ref inv  = 1.514e-08
  non-rope prefix untouched: True
== case: compressed (YaRN 16 / 65536, base 160000)
  inv_freq relL2      = 0.000e+00
  forward relL2       = 1.002e-08   (threshold 1e-06)
  inverse(fwd) vs x   = 2.094e-08
  inverse vs ref inv  = 1.353e-08
  non-rope prefix untouched: True
== YaRN activity: lowest-freq ratio yarn/plain = 0.062500 (= 1/16)
== L10 negative control: relL2(split-half, adjacent) = 1.325e+00
RESULT: ALL PASS          worst parity relL2 = 2.252e-08
```

Positions covered: 0, 1, 7, 8191, and random for the sliding case. For the compressed case: latent groups `j*ratio` (0, 2, 16), decode-style positions, 65534, 65535, and random. Heads = 2, head_dim = 512, rope on the last 64 entries only.

### Day-1 guards (`test_day1_guards`): 35 passed, 0 failed (ALL PASS, rc 0)

Key lines:

- **L5 AR plan, d_model 5120** (`fused` = straight AR+HcPost in use, `batch` = `VJ_BAR0_AR_BATCH`):
  - M=1..3 at 256-row tiles: 20, 40, 60 tiles (OK).
  - M=4..6 unfused: tile_rows 512, 40/50/60 tiles (OK).
  - M=7..8 unfused: tile_rows 1024, 35/40 tiles (OK).
  - M=4..8 with `fused=1, batch=0`: **REJECT**. There is no silent tile change.
  - M=4..8 with `fused=1, batch=1`: `ar-batch(UNVERIFIED)`, flagged.
- **Aliasing demo:** naive M=6 at 256 gives 120 tiles, and flag slot(tile 0) = slot(tile 64) = 0. The guard flags this. The chosen tile-512 plan maps all 60 tiles to distinct slots.
- **L6 rx:** M=1 sizing (122,880 B) holds M=1 and overruns at M=6 (737,280 B needed).
- **Layer classification (Item 3), 43 layers:** window-only [0,1] 2; ratio-2 non-source 15; ratio-2 kv-source [2,8,14] 3; ratio-1 kv+index [20] 1; ratio-1 non-source 15; ratio-1 index-only [24,28,32,36] 4; DSpark MTP [40,41,42] 3. Sum = 43.
- **Default registry (empty):** `straight coverage rank0: mla 0/43 layers straight`. Every shape prints a `WARNING: generic fallback` line with the +2,200 to +3,400 us/tok risk. Partial and full registries behave as expected (full: 43/43, no WARNING).
- **L12 real config:** 0 errors. One warning: `norm_topk_prob` is absent from `config.json`, so the model.py default (True) applies.
- **L12 negative controls, all rejected:** route_scale 1.0; swiglu_limit 0.0; norm_eps 1e-6; norm_topk_prob=false; original_seq_len 0; rope_factor 40; compress_rope_theta 40000; `Mixer::Gqa` on MTP layer 41; kv-source on window-only layer 0; one unwired swiglu clamp (0.0) among 40 MoE layers.

Full outputs: `build/rope_parity_output.txt` and `build/day1_guards_output.txt`.

## Findings that change the plan

1. **The L5 fix conflicts with the straight fused AR path.** `vm_engine.cpp:113-123` (`batch_ar_tile_rows`) says `vj_vm_verify_straight`'s `ar_tile_hcpost_ss_verify_m` requires exactly 256 rows per tile. The checklist's L5 fix ("tile_rows >= 512 for M > 3") would therefore silently disable the fused straight path, which is the Item 3 failure mode. At d=5120, M>=4 with fused AR+HcPost has no valid tiling except the never-run batch kernel. The planner therefore returns REJECT, not a silent 512.
2. **The checklist's shape classes overlap, and L20 was omitted.** The checklist says "ratio-1 (L21-39)" and "kv-source [2,8,14,20]". Config `compress_ratios` gives ratio 1 on L20-39, and L20 is a kv-source. The five overlapping classes were replaced with a partition by (ratio, kv, index, MTP): 7 shapes that sum to 43.
3. **No straight MLA program exists in the engine source.** `vm_engine.cpp` try_k straight list (L2544-2554) has `moe_tp`, `gdn`, `gqa`, `head`, `ple`, and `moe`. There is no `mla_straight` symbol. The empty default registry is therefore the honest state. Phase 3 must confirm it with a build audit (L9 source/sha check), not by trusting this file.
4. **Loader defaults are silently wrong for DS41.** `model.py` `ModelArgs` defaults differ from `config.json`: `route_scale` 1.0 vs 1.5, `swiglu_limit` 0.0 vs 10.0, `rope_factor` 40 vs 16, `original_seq_len` 0 vs 65536, `compress_rope_theta` 40000 vs 160000. A loader that skips any key runs wrong numerics with no crash. This is the L12 risk, and `validate_config` must run on every loader path.
5. **Name mapping.** The brief's `routed_scaling_factor` and `rms_norm_eps` are `route_scale` and `norm_eps` in config.json. Both are validated under those names.
6. **The Mixer check is only as good as its input.** `model.py` has no Mixer enum. The test passes an all-`Mla` vector, which is a placeholder. Phase 3 must pass the engine's real `bd.mixer`.
7. **Parity reference is a numpy mirror, not torch.** torch is not installed, so the direct cross-check is SKIP. The mirror uses the same float32 operation order (including the `1 - smooth` steps) and the C++ build uses `-ffp-contract=off`. Measured result: relL2 about 2e-8. I did not measure how much a non-mirrored angle path (for example float64 angles) would deviate, so that is not claimed here.

## Not covered by these guards (explicit gaps)

- L6: epoch reset at `1<<29`, FP16-wire flag on batch paths, missing `bd.barrier=true`, and the `__syncthreads()` after `sm_ell[m]`. These are engine-side changes and need Phase 3 code review.
- Item 3 ffn pre/post coverage (only MLA shapes are classified here).
- L12 swiglu numerics: only the wiring (clamp value per layer) is checked. The asymmetric clamp (up clamped both sides, gate only above) is not tested against a reference. `bias_vl` is not handled.
- L10 drafter side: the DSpark block attention must read the same layout. This is a Phase 3 item.
- Per-layer CPU parity of one real layer (L12, w2 twin) is not run.
- `VJ_BAR0_AR_BATCH` has never run on silicon. Any use needs a gpuq-approved run first.

## Phase 3 drop-in integration checklist

1. **Copy, don't edit in place.** Copy `vj_rope_complex_yarn.hpp` and `vj_ds41_day1_guards.hpp` into the DS41 engine include path. Compile host references with `-ffp-contract=off`.
2. **Cache layout (L10).** Set the cache layout to `ds41::kDs41RopeLayout` (AdjacentPairComplex). `vm_engine.cpp:1912-1925` (`QkNormRopeKv`) currently documents split-half and uses `blueprint::rope_inv_freq`. That is the Hy4 site and must be switched for DS41, with the DSpark block attention reading the same cache.
3. **RoPE tables.** Build `build_table(ds41_sliding_rope(64), max_seq_len)` for compress_ratio 0 layers and `build_table(ds41_compressed_rope(64), max_seq_len)` for compressed layers. Rotate the last 64 entries of q and kv with `rotate_tail_at`. Use `compressed_prefill_position` and `compressed_decode_position` for latents. Upload cos/sin (or inv_freq) to device and keep the fp32 angle product.
4. **Loader.** Call `validate_config(cfg, blueprint.mixer)` in the config loader. Read `route_scale`, `swiglu_limit`, `norm_eps`, `original_seq_len`, `rope_factor`, and `compress_rope_theta` from `config.json`. Do not rely on `ModelArgs`-style defaults.
5. **Swiglu wiring.** After blueprint binding, call `validate_swiglu_wiring(swiglu_clamp_exp, 10.0)`. Fail startup on any error. Wire `vj_swiglu_apply` into `vj_moe_dot8.hip` (4 call sites, per checklist item 7).
6. **AR tiling (L5/L6).** At engine init call `plan_ar_tiles(M_max, d_model, fused_required, batch_env)`. Fail on `REJECT`, and log `BatchKernelUnverified` loudly. Reconcile the result with `batch_ar_tile_rows`, which hard-codes 256 on the non-multisequence path.
7. **rx check.** Before each batch launch call `rx_fits(M, tp, d_model, wire_bytes, s.rx_bytes)`. The engine's own check at `vm_engine.cpp:2659-2660` uses the same formula.
8. **Straight coverage (Item 3).** At rank0 startup call `straight_coverage_report(cfg, registry, std::cerr)`. Register each MLA shape only when its straight program is built and wired. With `VJ_DS41_STRICT_STRAIGHT=1`, abort when `all_straight()` is false.
9. **Silicon.** `VJ_BAR0_AR_BATCH` has never run. Its first run needs a gpuq-approved reservation. Re-run `test_day1_guards` against the real engine blueprint, not the all-`Mla` placeholder.
10. **Rerun the offline gates after any change:** `python3 -I test_rope_parity.py` and `build/test_day1_guards` (build line in its header).
