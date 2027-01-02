# STEP 0 REPORT: w16-step0-p0-fixes

All work is CPU-only. No GPU, `/dev/kfd`, `gpuq` or `rocm-smi` was touched, and no live tree was edited. HSACO work is `hipcc --offload-arch=gfx906 -O3` compile only.
`$WORK` = `/srv/dev-bulk/builds/vj-ds41-1214/w16-step0-p0-fixes`. The source is a copy of w11's `src` with `build*` excluded; the build is `$WORK/build-cpu`.

| Gate | Result |
|---|---|
| 0.1 `scale_of()` resolves 47,589 / 47,589 real pairs | **PASS** |
| 0.2 `--dump-fp32` of real `layers.0.ffn.experts.0.w1` is byte-identical to an independent NumPy decode | **PASS** (`cmp` clean) |
| 0.2 real `--recipe b --trunk-w4 --verify-pack` on shard 5 (pruning 384→160) | **PASS** (rc=0, numbers below) |
| 0.3 `wo_a` is `F8_E4M3` + `F8_E8M0` with 32×32 blocks; verbatim vs `--trunk-w4` byte delta recorded | **PASS** (per-GPU figure is derived, see 0.3) |
| 0.4 every split object meets the HSACO gate | **PASS** (34 / 34 object builds) |
| 0.5 `real_schema.json` has dtype and shape for 96,085 / 96,085 tensors | **PASS** |
| `bash tools/privacy_audit.sh` | **PASS**, rc=0 (working tree only; this copy is not a git repo, so the history scan was skipped) |

Full ctest is 345 of 350 passed, with 4 skipped. The 5 failures are the same 5 that fail in the untouched w11 build, so they are not caused by Step 0: `test_tools`, `test_cli_reference`, `test_interp_dense_qwen3`, `test_interp_qwen4exp_e2e`, `test_universal_e2e`. Log: `ctest_full.log`.

## 0.1 `scale_of()` stem aliases
- **Change:** `core/safetensors_reader.cpp` now also probes `strip(".weight") + {".scale", ".scale_inv", "_scale"}`, after the legacy suffixes.
- **Unit test:** `test_scale_of_stem_aliases` in `tests/test_safetensors_reader.cpp` (ctest `test_safetensors_reader`). It uses a 1214-style fixture and passes. It also covers the negative cases: no scale at all, and a lookalike `.scales`.
- **Real-index gate:**
  1. `real_schema.json` supplies the real tensor names, dtypes and shapes.
  2. `scripts/make_sparse_fixture.py` builds `real-fixture/`, which has the real header of all 48 shards and sparse zero payloads, about 18 MB on disk.
  3. `build-cpu/vj_scale_audit real-fixture` runs the real `SafetensorsSet::open` and `scale_of` over it.
- **Output:** `tensors=96085 pairs=47589 resolved=47589 unresolved=0 spurious_other_resolutions=0`. The log is `logs_scale_audit.txt`.
- **Not re-measured:** I did not rerun the pre-fix baseline. The "0 / 47,589 today" figure is Opus's.
- **Side fix:** `rig_planner.cpp` now classifies `*.scale` as Norm (metadata). Otherwise `.scale` grids of expert tensors were counted as routed-expert weights.

## 0.2 I8-packed FP4 (`tools/vj_fp8_pack.cpp`)
- **Decode rule:** `normalize_packed_fp4()` re-describes an `I8` tensor as FP4 codes (logical cols = 2 × stored cols) only if all of these hold:
  - it has a scale companion of dtype E8M0;
  - `scale.rows == weight.rows`;
  - `scale.cols * 32 == 2 * weight.cols`;
  - `n_bytes == rows * cols`.
- **Fail-loud:** any other `I8` + scale pairing exits non-zero with the message `I8 tensor <name> has scale ... unsupported geometry`.
- **Unscaled `I8`:** an `I8` tensor with no scale is left alone.
- **Real 1214 names:** the tool now handles the unprefixed `layers.N.` / `mtp.` names. Before this, `layer_of()` and the drafter test needed a leading `.`, so pruning would never have fired on real names.
- **ctest:** `test_i8_packed_fp4` passes. It checks decode against a hand-written E2M1/UE8M0 reference and covers 4 fail-loud cases.

**Bit-exactness gate:**
- Command: `vj_fp8_pack real-shard3 --dry-run --dump-fp32 layers.0.ffn.experts.0.w1.weight=dump_cpp_w1.f32`.
- Independent decode: `scripts/numpy_decode_fp4.py`. It was written from the format definition only, with no shared code, and uses the same convention as w7's `naive_fp4_sumsq` (low nibble = even column, sign = bit 3, 2^(e−127) per 32 columns).
- Both outputs are `[2304, 5120]` fp32, 47,185,920 B, sha256 `064c78cb474cfc2143c5df803b24b7e163c1693720d8dcba156aa73e19e26209`. `cmp` is clean.
- Shard 3 reports `packed FP4 (I8): 1152 tensor(s)`.
- I compared against my own NumPy decode written to w7's convention, not by running w7's code.

**Real shard 5 (layer 2 plus 8 vision tensors): `--recipe b --trunk-w4 --metrics full --stride 1 --verify-pack`**

Logs: `logs_shard5_full_write.txt`, `logs_shard5_full_verify_stride1.txt`. Both exit with rc=0.
- **Pruning:** 160 of 384 experts kept. 672 expert tensors were dropped and 480 re-indexed. The gate bias, `bias_vl` and gate weight were sliced to 160 rows and verified byte-identical.
- **Coverage:** 486 tensors converted, 34 copied verbatim, and 486 of 486 converted tensors were verified from the stored payload (5,786,828,800 weights).
- **Overall:** cosine **0.933371**, relL2 **0.391559**, max |err| 0.14966. As-stored and end-to-end are identical because there is no rotation. The preset declined FWHT because the bank is already FP4.
- **Per role (cos / relL2):**

| Role | Format | Cos | relL2 |
|---|---|---:|---:|
| `attn.wq_b` | Q4 | 0.99517 | 0.0985 |
| `attn.wo_b` | Q4 | 0.99521 | 0.0981 |
| `attn.indexer.wq_b` | Q4 | 0.99500 | 0.1003 |
| `ffn.shared_experts.w1` | Q4 | 0.99521 | 0.0981 |
| `ffn.shared_experts.w2` | Q4 | 0.99486 | 0.1017 |
| `ffn.shared_experts.w3` | Q4 | 0.99518 | 0.0984 |
| `ffn.experts.w1` (160 experts) | Q2 | 0.91151 | **0.4637** |
| `ffn.experts.w2` (160 experts) | Q3 | 0.98063 | 0.2000 |
| `ffn.experts.w3` (160 experts) | Q2 | 0.91138 | **0.4639** |

  The W4 trunk relL2 of about 0.098 matches Opus's "real W4 = 0.098". The Q2 expert error (relL2 0.46) is large and is a quality risk. This is a weight-space number only; I ran no model-level evaluation.

**Exact bytes (shard 5):**

| Item | Bytes |
|---|---:|
| Source tensor payload | 7,431,397,080 |
| Stored payload | 2,160,466,648 |
| **Saved** | **5,270,930,432 (70.93%)** |

  - **Routed experts plus gate slices:** 7,219,445,760 B → 2,007,048,960 B. Pruning 384→160 alone would leave 3,008,102,400 B; the Q2/Q3 re-quantisation of FP4 then removes another 1,001,053,440 B.
  - **Non-expert tensors:** 208,016,088 B → 153,417,688 B. `--trunk-w4` accounts for 54,598,400 B of that on this layer.

## 0.3 `wo_a` is FP8, not BF16
- **Real schema (`layers.2.attn.wo_a`, shard 5):**
  - weight `F8_E4M3 [8192, 4096]`;
  - scale `F8_E8M0 [256, 128]`;
  - block = 8192/256 × 4096/128 = **32 × 32**.
  - The brief wrote `[32,32]`, which is the block size, not the scale shape.
- **Ledger:** `attn.wo_a | verbatim | source 33,587,200 | stored 33,587,200`. The verbatim baseline matches the file bytes: 33,554,432 weights + 32,768 scales.
- **BF16 assumption vs reality:** BF16 would be 67,108,864 B per layer, so it overstated each layer by 33,521,664 B.
- **Per-GPU effect (derived, not measured on a GPU):**
  - Rank 0 owns 3/8 of the o_groups, so the overstatement is 12,570,624 B × 40 layers = **0.5028 GB**.
  - Corrected verbatim baseline = 4.3410 − 0.5028 = **3.8382 GB/GPU**.
  - `--trunk-w4` is **−0.734 GB**, matching Opus's ≈ −0.73 GB (not −1.237).
  - `--trunk-w4 --head-w4` is −0.831 GB.
  - The 3/8 share and the 4.3410, 3.1038 and 3.0073 constants are taken from the sim and Opus. I did not re-derive them.
  - `--trunk-w4` leaves `wo_a` verbatim, so its absolute 3.1038 GB figure is unchanged.
- **Sim effect:** the modelled verbatim M=1 rate moves from 88.8 to 96.5 tok/s. This is a model output, not a measurement.
- **Edits not applied.** I did not edit other workers' trees. The patches are in `docs-fix/`:
  - `calibrated_ds41_sim.py.patch`
  - `DS41-1214-MEMORY.md.patch`
  - `prompt.txt.patch` (the w14 prompt)

## 0.4 HSACO split
**Sources:** `hsaco-split/` holds the w3 and w4 originals with selector macros added. The unmodified originals are kept in `hsaco-orig/`. Patches: `hsaco_router.patch`, `hsaco_mla.patch`.
- **Router:** `-DVJ_ROUTER_ONLY_R=<1..6> -DVJ_ROUTER_ONLY_K=<3|6>` gives 12 objects, `vj_router_r{R}k{K}.hsaco`. That covers the brief's r2k3, r3k6 and r6k6 and all the others. A variant object's launcher serves only its own (R,K) and returns -2 for others, so the loader must pick the object.
- **MLA:** `-DVJ_MLA_PART=2` gives `vj_mla_kv_ring.hsaco` (ring write, idx build, gather). `-DVJ_MLA_PART=1 -DVJ_MLA_ONLY_MT=n` gives `vj_mla_olora_mt{1,2,4,8}.hsaco`. The brief's single `vj_mla_olora.hsaco` cannot work, because the four MT kernels alone total about 50 KB.
- **Legacy build:** the default build with no selector macros still produces the all-in-one object.
- **`window_ring_write_kernel`:**
  - It was 24,936 B of code by itself. A split alone could not fix it.
  - Rewritten as two passes over the 16 packed bf16 words.
  - **VGPR 88 → 46** (rocm 6.4.1) and 47 (therock-7.12), with 0 spills.
- **Parity (CPU emulation of the real `.hip`, original vs rewritten):**
  - `window_ring_write`: 480 configurations, byte-identical. They span two formats, ring and no-ring, odd offsets, zeros, outliers, tiny-amax and lattice ties.
  - o_lora, a reduced set: 14 configurations (flags 0 and 3 only), identical.
  - Scripts: `scripts/parity_ring.py`, `logs_parity_ring.txt`.

**Audit:**
- Script: `scripts/hsaco_audit.py`. Table: `HSACO_SPLIT_GATE_TABLE.md`. Raw data: `hsaco-new/audit_{rocm641,therock}.json`.
- It covers 17 objects, each built under both toolchains (/opt/rocm 6.4.1 and /srv/dev/opt/therock-7.12), which gives 34 object builds.
- **Result: all 34 pass the hard gate.**
  - Max `.text`: 24,036 B (rocm641 `r6k6`).
  - Max VGPR: 63 (therock `olora_mt8`).
  - 0 spills and 0 scratch in every object.
  - `lds_dword=0`, `s_bfe_i64=0`, `buffer_wbinvl1=0` and 0 scratch instructions in every object.
  - `vj_hsaco_gate` also passes for all of them.
  - Sanity check: the unsplit originals fail the same audit.
- **Notes:**
  - `lds_dword` is the ISA-scan count of LDS-DMA loads. The `olora` kernels use 2–16 KB of ordinary LDS, which is allowed.
  - The audit gates on `.text <= 24,576`. The tool's own rule is strictly below 24,576, which is also met.
  - rocm641 `r6k6` has only 540 B of headroom.
- **Differences from the w14 table:** w14's tree carries its own modified copies of both `.hip` files, so its numbers differ from mine (for example MLA `.text` 56,796 B there vs 78,044 B for the original here). The w4 original reproduces the brief's 88 VGPR and 181,220 B.
- **Not covered:** `vj_verify_tropical_argmax_tp3` was 24,584 B in w14's table, which is over the limit. I did not touch it; w14's table would still show it above 24,576 B.
- **Gate manifest:** I copied w14's DS41 kernel entries into `ops/kernels/hsaco_gates.txt`. Without them the gate rejects the unlisted kernels.

## 0.5 `real_schema.json`
- **Output:** `/srv/dev-bulk/builds/vj-ds41-1214/real_schema.json`, 14.8 MB. It holds 96,085 tensors, each with dtype, shape, shard and data_offsets. 0 are missing or extra against the real index and 0 are in the wrong shard.
- **Method:** `scripts/fetch_headers.py`. Shards the downloader had marked done were read from local disk (shards 1–12 and 15). Shards 13, 14, 16 and 17–48 were fetched header-only: `Range: bytes=0-7`, then `bytes=0-(8+N)`. All Range calls returned 206. The total over HTTP was 7,834,707 B, and the User-Agent is the one the w1 downloader uses.
- **Revision:** the fetch used the full revision `8108c1f477ea07125394e8be834696f6f9b13cfe`, from `download_state.json`.
- **Cross-check:** the Range-fetched headers of the partially downloaded shards 13, 14, 16 and 17 match the headers on disk exactly (0 mismatches).
- **Dtype histogram:**

| dtype | Count |
|---|---:|
| `F8_E8M0` | 47,589 |
| `I8` | 47,232 |
| `BF16` | 520 |
| `F32` | 387 |
| `F8_E4M3` | 357 |

  The scale count equals the number of weights that have scales: 47,232 `I8` routed experts plus 357 `F8_E4M3` trunk weights.

## Caveats
- The `vj_fp8_pack` summary header prints `architecture: deepseek_v41, 0 layers, 0 routed experts`. The summarizer does not read the 1214 config keys. I did not change it, and the pack results above do not depend on it.
- Verified HSACO objects are compile-only. Nothing has run on silicon.
- I passed no `--expert-keep-list` to the shard-5 runs, so which 160 experts were kept is the tool's default choice, not a calibrated one. The byte counts do not depend on it, but the per-role error figures might.

## Files
Under `$WORK`:
- `step0_src.patch`: all source changes against w11's `src`
- `src/`: the modified source tree
- `scripts/`: `fetch_headers.py`, `make_sparse_fixture.py`, `numpy_decode_fp4.py`, `hsaco_build.sh`, `hsaco_audit.py`, `parity_ring.py`
- `hsaco-new/`: split objects and audit JSON
- `docs-fix/`: patches for the 0.3 docs and sim edits
- logs: `logs_*`, `ctest_full.log`
