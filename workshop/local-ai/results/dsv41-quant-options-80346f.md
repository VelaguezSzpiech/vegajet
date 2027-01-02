# DeepSeek-V4.1-Flash-1017: quant and build options for 2× MI50 + 3070 (80346f, 2026-11-13)

**Status:** research only. No GPU work, no weight downloads. Only HF API listings, READMEs, small JSON/TXT files and
**GGUF/safetensors header bytes (HTTP range reads, ≤4 MiB each)** were fetched. Research ids Q1250–Q1262
(`results/research-log-mi50.md`).

**Labels:**
- **EXACT**: read from GGUF/safetensors headers or publisher allocation files.
- **VERIFIED**: byte comparison of fetched ranges.
- **E**: external claim, with its URL; never measured here.
- **INF**: inference, with the math shown.

GB = 10⁹ B, GiB = 2³⁰ B.

**Baseline:** ISTA Coder IQ2_XXS (`ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF` @ `54229d38`). The GPU
capacity figure (60.16 GiB of weights on 2× MI50 at 64 K) and the "Strata class" rate (135 GB/s effective) come from
`results/dsv41-placement-model-80346f.md` §2e and §3.

## 0. Key findings

1. **Exact baseline tensor table (EXACT).** Read from the range-fetched headers of Coder shards 2–5: 1042 tensors,
   72,117,719,488 B.
   - Routed experts: **66.037 GB**.
   - Dense: **6.081 GB**, of which 5.626 GB is read per token (everything except `token_embd`).
   - Expert bytes read per token: 6 × 66.037 / 192 = **2.064 GB**. Total per token: **7.69 GB, 73 % dense**.
   - This confirms the placement model's ASSUMED split (5.55 / 2.07 GB).
2. **The Coder is a byte slice of the unpruned IQ2_XXS set (VERIFIED).**
   - Per-tensor types are identical across all 1042 tensors, against ISTA's `rco-allocation.txt`.
   - Six 64 KiB samples (layers 0, 17, 39; expert positions j = 0 and 191, against base ids `kept[L][j]`) match byte
     for byte.
   - ISTA's card states the same: "every other tensor equals the IQ2_XXS build".
   - **So a custom kept list, or an IQ1_M Coder, is a pure byte copy. No requantization is involved.**
3. **The dense types are identical in all three ISTA builds (EXACT, allocation files).**
   - 244 × Q5_K: attention q_b, o_a, o_b, shared experts, `engram_kv`, `output`, `token_embd`.
   - 80 × Q8_0: `attn_q_a`, `attn_kv`.
   - 67 × BF16: router, indexer, compressor.
   - 531 × F32.
   - RCO's dense ladder was Q5_K/Q6_K/Q8_0, and it always picked Q5_K.
4. **A BF16 dense source exists as one file (EXACT).** Unsloth `UD-Q8_K_XL` shard **00009-of-00009** (16,835,109,952 B,
   sha256 `df33722d…`, pinned in Strata's `tools/dsv41/download_gguf.json`) holds **all 922 non-expert tensors**:
   - 350 BF16 + 571 F32 + `token_embd` BF16;
   - the same names and shapes as ISTA's (0 shape differences);
   - shards 2–8 hold only experts and Engram.

## 1. Community and publisher quants of 1017

Strata's gfx906 type support (EXACT):
- `src/dsv41/ds4_iq.cu` `supported()` / `DS4_IQ_SWITCH`: experts in IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
  IQ3_S, IQ4_XS, IQ4_NL, Q2_K, Q3_K, Q4_K, MXFP4, plus Strata's trellis TQK4/5/6/7.
- Q5_K and Q6_K exist only as dense GEMV types.
- Dense matrices (`ds4_model.cu:2189–2254`): BF16, Q8_0, Q4_K, Q5_K, Q6_K. **No Q4_0, Q5_0 or IQ dense.**

Backbone sizes exclude Engram unless the table says otherwise. Quality numbers are each publisher's own harness and
must not be compared across rows.

| Repo (rev) | Backbone | Experts / layer | Types (EXACT from headers unless noted) | Published quality (E) | Strata? |
|---|---:|---:|---|---|---|
| ISTA GSQ-RCO **IQ1_M** (`65d53bc8`) | 120.72 GB | 384 | experts IQ1_S ×83, IQ1_M ×15, IQ2_XXS ×20, IQ2_S ×2; dense as baseline | AIME25 / GPQA-D / LCB v6 avg **98.7 %** of base ([card](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF)). Strata harness: KL **0.217**, top-1 82.5 % (`~/src/strata-dsv41-gfx906/docs/DEEPSEEK41.md`). zephel01 harness: KL 0.385 | yes (official in Strata setup) |
| ISTA GSQ-RCO **IQ2_XXS** | 138.23 GB | 384 | IQ1_M ×60, IQ2_XXS ×42, IQ2_XS ×18 | 100.0 % task avg. Strata: KL **0.171**, top-1 83.7 %, PPL 3.630 vs ref 3.140 | yes |
| ISTA GSQ-RCO **IQ2_XS** | 155.22 GB | 384 | IQ2_XXS ×76, IQ2_XS ×27, IQ2_S ×16, IQ3_XXS ×1 | 99.8 %. Strata: KL **0.109**, top-1 87.2 % | yes |
| **ISTA Coder IQ2_XXS (baseline)** | 72.12 GB | 192 | = IQ2_XXS slice | SWE-bench Verified 77.0 vs 81.2, LCB 88.57 vs 89.71 ([card](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF)). Strata: KL **0.397**, top-1 76.4 %; per domain code 0.230, agent 0.199, English 0.476, multilingual 0.777. zephel01: KL 0.582 | yes |
| Abiray Uncensored-GSQ-RCO-Coder (`cfe5da6d`) | 72.12 GB | 192 | Coder layout (abliterated) | none read | likely; no reason to switch |
| unsloth UD-IQ1_S (`2688c0c3`) | 122.38 GB | 384 | experts IQ1_S ×88, IQ2_XXS ×32 (115.23 GB); dense **Q6_K** ×219, Q5_K ×65, Q8_0 ×39 (6.61 GB, +17 % over ISTA's per token); Engram IQ4_NL | wiki KL 0.457, top-1 82.8 %; long17k 0.364 ([docs](https://unsloth.ai/docs/models/deepseek-v4.1-flash)) | types yes; not tested |
| unsloth UD-IQ1_M | 139.8 GB | 384 | IQ1_S ×45, IQ2_XXS ×51, IQ2_XS ×14, IQ2_S ×10; dense Q6_K / Q8_0 | KL 0.314, top-1 87.1 % | types yes |
| unsloth UD-IQ2_XXS | 165.3 GB | 384 | adds IQ3_XXS and Q2_K; Engram **Q5_K** (135.2 GB) | KL 0.203, top-1 90.5 % | experts yes. Engram Q5_K: **unverified** (the engine names Q6_K / IQ4_NL / MXFP8) |
| unsloth UD-Q2_K_XL | 182.8 GB | 384 | 7 MXFP4 tensors + IQ2/IQ3 | KL 0.138 | likely |
| unsloth UD-Q8_K_XL | 508.4 GB total | 384 | MXFP4 experts, **BF16 dense** | KL 0.0048 | yes (Strata's reference set) |
| peasantsmith Maya-S / Maya-XS (`928ffcc3`) | 178.2 / 115.3 GB (README) | 384 | IQ2_XXS + IQ3_XXS / IQ1_S experts, **Q8_0 dense**, Engram Q6_K | top-1 92.6 % / 87.5 %, NLL +3.2 % / +8.7 % vs original ([card](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF)) | yes (Strata's engine is a port of maya-ds4). Q8_0 dense ≈ +50 % dense bytes per token |
| patrickbdevaney REAP192-L3 (`a0338fe8`) | 91.86 GB | **192** (REAP) | experts 2.46 bpw (IQ3_XXS on 9 protected layers, IQ2_XS / XXS / S); dense Q8_0 / Q6_K; **no Engram** (row files) | kl32 0.508, top-1 77.25 %, **failed its own gate** ([card](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-REAP192-GGUF)) | types yes; layout from an older PR-#28696 branch, unverified. Larger and slower than baseline |
| zephel01 E256 JA256 (`f4e68196`) | 207.1 GB **incl. Engram** (split not checked) | 256 | mixed IQ1_S / IQ2_* | KL 0.383, top-1 75.2 %; ISTA Coder 0.582 and IQ2_XXS 0.314 on the same 8 seqs ([card](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1017-E256-IQ2_XXS-32G96G-GGUF)) | types likely |
| zephel01 LDLQ 132G / 139G | 275.8 / 283.0 GB incl. Engram | 384 | mixed | KL 0.194 / 0.182 | likely |
| cliecy V6 / V6d / V6e reap192 (`007a0ffe`…) | 199.2 GB incl. Engram | 192 | IQ2_XS / IQ2_S experts, Q6_K dense, Engram **Q4_K** | V6e (176 code + 16 general): KL 0.398 vs V6 1.080 overall; code KL 0.186 vs 0.192 ([card](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-V6e-codezh-reap176gen16-IQ2XS-GGUF)) | experts yes; Engram Q4_K unverified |
| aaa2015 Q2-dense-q4 | 337 GiB | 384 | Q2_K experts, **Q4_K dense** (imatrix) | none (M2 Ultra 38–44 t/s) | yes, too large |
| ggml-org Q2_K / Q2_K_S; mrfakename Q2_K…Q8_0 | 264–508 GB | 384 | stock llama.cpp | none read | yes, too large |
| antirez ds4 / AtomicChat DwarfStar / nazeshinjite | 365.7 GB single file | 384 | IQ2_XXS + Q2_K experts, Q8 dense; ds4 file layout | none | **unverified** layout |
| Starw1 IQ2_XXS + MXFP8 Engram | 138.24 GB + 202.8 GB | 384 | ISTA IQ2_XXS + byte-exact MXFP8 Engram | n/a | yes (`--engram`) |
| kaushikvira / mehen0107 GSQ-agentic-strata, Snowsh1ne GSQ-217 | 153 GiB / 217 GiB | 384 | **Xolotl** formats: Q2_0, ternary, PTQ1_0 per expert, `.part-NN` | proxy error only; Snowsh1ne PPL gap | **no** |
| WaveCut `*-NInfer-v3` | 77.1 GB `.ninfer` | 192 | Coder bytes repacked | — | **no** |
| Lucebox ROCMFP2S / 23S | 383–405 GB | 384 | ROCMFP custom blocks | KL 0.194–0.265 | **no** |
| beamster Sushi-STQ-1.75bpw | 332 GB | 384 | STQ trellis safetensors (Apple) | KL 0.158, top-1 89.1 % | **no** |
| local-inference-lab FLARE; JMNI-Labs TrellisMX-FLARE | ~490 GB | 384 | FLARE packages (TP4 / TP2) | — | **no** |
| hyukudan strix-dense-U6 | 7.59 GB overlay | — | 321 dense tensors at "U6" (6.5 bpw), its own engine | — | **no**; idea only |
| EXL3 (bertholomus, LibertAIDAI, 0xSero, …), MLX, NVFP4, MXFP4 safetensors | — | — | — | — | **no** |

**Verdict.** No published GGUF beats the baseline on **both** size and quality for this box.
- Everything 384-expert is ≥ 120.7 GB and cannot be GPU-resident.
- Unsloth and Maya spend more bytes on dense (Q6_K / Q8_0), which is 73 % of the per-token traffic.
- The only 192-expert alternative Strata can load, REAP192-L3, is bigger (91.9 GB) and weaker (it failed its own gate).
- **The useful levers are custom builds from ISTA's own bytes** (§3, §4).

## 2. Dense-trunk re-quantization

**Exact dense table of the baseline (EXACT).**

| Tensor ×count | Type | GB | Read per token? |
|---|---|---:|---|
| `attn_q_b` ×40 [1280→32768] | Q5_K | 1.153 | yes |
| `attn_output_b` ×40 [8192→5120] | Q5_K | 1.153 | yes |
| `attn_output_a` ×40 [4096→8192] | Q5_K | 0.923 | yes |
| `ffn_{gate,up,down}_shexp` ×120 | Q5_K | 0.973 | yes |
| `output` | Q5_K | 0.455 | yes |
| `engram_kv` ×2 [25600→6144] | Q5_K | 0.216 | yes |
| `attn_q_a` ×40 | Q8_0 | 0.279 | yes |
| `attn_kv` ×40 | Q8_0 | 0.111 | yes |
| Router `ffn_gate_inp` ×40, indexer ×16, compressor ×7 | BF16 | 0.203 | yes |
| `hc_*_fn` ×80 | F32 | 0.157 | yes |
| norms, sinks, biases | F32 | ~0.003 | yes |
| `token_embd` | Q5_K | 0.455 | no (row lookup) |

Read per token: Q5_K 4.874 GB + Q8_0 0.390 + BF16 0.203 + F32 0.159 = **5.626 GB**.

**Sources to quantize from.**
- **Recommended: Unsloth UD-Q8_K_XL shard 9 (16.84 GB, BF16).**
  - It is one contiguous file and can be fetched with `scripts/fetch_hf_verified.sh`, which checks size and sha256.
  - It is a BF16 rendering of DeepSeek's FP8 dense. Whether it is an exact upcast is **not verified**.
  - It needs about 17 GB of disk. That fits `/` (305 GB free). `$MNT/coding` is too tight after the current downloads.
- **Alternative: the original `deepseek-ai/DeepSeek-V4.1-Flash-1017` (EXACT from the safetensors headers of all 48 shards).**
  - Dense = 6.837 GB F8_E4M3 + E8M0 scales, plus 2.846 GB BF16 (mostly `embed` / `head`), plus 0.157 GB F32 = **9.85 GB**.
  - It is scattered across shards 2–43 and 47–48: ~0.17 GB per shard, 1.32 GB in shards 2 and 43.
  - The tensors could be range-fetched by their header offsets, but nothing verifies them per tensor, and the FP8
    would need a dequant step. Use it only if Unsloth's BF16 must be ruled out as a source of error.
- The original's dense is **FP8**. Q8_0 is therefore effectively lossless; Q5_K and Q4_K are real compression.

**Tools (local Strata fork, `~/src/strata-dsv41-gfx906/tools/dsv41/`).**
- **`dense_requant.py`**
  - Quantizes BF16 dense matrices to Q4_K, Q5_K, Q6_K or Q8_0 with ggml's own `ggml_quantize_chunk` (ctypes
    `libggml-base.so`).
  - **Input is a *pack* built by `pack_gguf.py` from a BF16-dense GGUF** (its docstring names "BF16 in the unsloth
    GGUF").
  - Default selection: `layers.N.attn.*` and `shared_experts`. It excludes norms, `hc_` and the router, and does not
    touch `head` or `embed`.
  - Output is `dense.bin` + `dense.json`, consumed by `pack_gguf.py --dense-override`.
  - No imatrix, and no error check (size only).
  - A pack needs the whole UD-Q8_K_XL set (508 GB). Use shard 9 directly instead: the tool's `_job()` is 20 lines and
    works on any BF16 memmap.
- **Trap (EXACT, `docs/DEEPSEEK41.md:74`):** for the ISTA six-shard sets, "do not add `--skip-tensors` or
  `--dense-override`: that packs without an error and gives garbage text". The six-shard layout stores `wo_a` as one
  2-D tensor, and the pack splits it into slices.
  **So write a new standard GGUF instead:** the Coder's tensors with the chosen dense tensors replaced, copying the
  metadata unchanged. Do not use the override path.
- `requant_gguf.py`
  - Requantizes **float** tensors only (`typ in (1, 30)`). On the Coder it would leave the Q5_K dense alone.
  - Used for experts, it needs a float or MXFP4 source, i.e. the 508 GB set.
  - It has recipe, imatrix and resume support.
- `make_imatrix.py` builds a per-expert imatrix from the engine's calibration dumps. It covers experts only.
- `tq_convert.py` re-encodes experts as trellis types (4–7 bit). It does not help the size goal.
- Not needed for this work:
  - `pin_coder.py`: pins a set and checks that experts and router agree;
  - `ista_intake.py`: download, hash and pack only ("Nothing here requantises or rewrites a GGUF");
  - `drafter_pack.py`: DSpark, from DeepSeek shards 44–46.
- **llama.cpp `llama-quantize`** (`--tensor-type`, `--imatrix`) is the stock alternative but is not needed: ggml's
  quantizer via ctypes is the same code. Not checked here for `deepseek41`.
- Public imatrices (E, not read): `mrfakename/.../imatrix` 0.78 GB and `cliecy/.../imatrix.gguf` 0.79 GB. Whether they
  cover the dense tensors is **unverified**.

**ISTA's pipeline.** GSQ (https://github.com/IST-DASLab/GSQ) and RCO (https://github.com/IST-DASLab/RCO) are public.
ISTA's Q5_K dense is **GSQ-optimized** (learned grid and scales), so a plain-ggml Q4_K from BF16 starts at a
disadvantage. ISTA publishes no re-prune script. `kept-experts.json` plus the slice rule (§0.2) is enough.

## 3. Custom expert selection

**No existing tool fits.**
- Nothing in Strata's tools slices experts.
- cliecy publishes `tools/prune_experts.py` (gguf-py) in the HF dataset `cliecy/DeepSeek-V4.1-Flash-1017-pruning-eval`.
  It cuts `ffn_{gate,up,down}_exps`, `ffn_gate_inp`, `exp_probs_b` and `exp_probs_b_vl` along the expert axis and sets
  `expert_count`. **LEAD:** described in the cliecy READMEs, source not read. It expects the whole unpruned GGUF on disk.

**Recipe** (all EXACT layout facts):
- `ffn_*_exps` are [5120 or 2304, 2304 or 5120, 384], expert outermost, so each expert is one contiguous byte range
  (8.6 MB average at IQ2_XXS).
- `ffn_gate_inp` is BF16 [5120, 384]: one 10 KiB row per expert.
- `exp_probs_b` and `exp_probs_b_vl` are F32 [384].
- All other tensors are copied from the local Coder.
- Metadata comes from Coder shard 1 (`expert_count` 192 is unchanged).

**Self-test (exact):**
- Slicing the unpruned IQ2_XXS with ISTA's own `kept-experts.json` must reproduce each Coder tensor's bytes, i.e. equal
  per-tensor sha256.
- `pin_coder.py`'s checks (router and expert counts agree) then apply.
- Sort order of the kept ids is free, but the router, biases and experts must use the same order.

**Sourcing bytes:**
- Full unpruned shards via `fetch_hf_verified.sh` (sha256-checked, S5): IQ2_XXS 138.2 GB or IQ1_M 120.7 GB on `/`.
- Or **HTTP range reads of only the needed experts**: 16 swapped experts per layer = 16 × 0.344 GB = **5.5 GB**
  (IQ2_XXS); a full IQ1_M Coder = 57.3 GB.
- Range reads have **no per-tensor hash**. Mitigate with:
  - strict Content-Range and length checks;
  - a second fetch of the same range and a comparison of the two;
  - the self-test against the Coder's own experts.
- Prefer the full verified download where disk allows.

**Effort (INF):**
- ~200 lines of Python: a GGUF v3 reader/writer, reusing ISTA's dependency-free `convert_ds41_upstream.py` or gguf-py
  via `python3 -I`.
- About half a day to write and self-test. Assembly is I/O-bound (~72 GB written, ~10 min on NVMe).
- Plus the download.
- No GPU is needed until the KL gate.

## 4. Recommended builds (ranked)

Speed model:
- t ≈ bytes per token / 135 GB/s, plus ~1 ms of hops, KV and Engram.
- Baseline references (`dsv41-placement-model` §4): **11.1–14.2 t/s** with CPU overflow (a); **17.0–17.6** with the
  3070 holding ~4 layers of experts (b).
- **All speed numbers are INF.**

### B1. "Coder-IQ1_M": ISTA's kept list sliced from the unpruned IQ1_M set

| Item | Value |
|---|---|
| Size | experts 57.278 GB (EXACT from the allocation file) + dense 6.081 = **63.36 GB**; on GPU **58.58 GiB** of the 60.16 GiB capacity: **fits both MI50s with ~1.6 GiB slack**, no CPU or 3070 tier |
| Bytes per token | 5.626 + 6 × 57.278 / 192 = **7.42 GB** (−3.5 %) |
| Speed | 7.42 / 135 = 55 ms + 1 → **≈17.9 t/s** all-GPU: **+26–61 %** over (a), ≈ +2–5 % over (b), and the 3070 is free for DSpark |
| Quality (E) | unpruned IQ1_M vs IQ2_XXS: task average 98.7 vs 100 % ([ISTA](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF)); Strata KL 0.217 vs 0.171, so ≈ +0.05 KL (`docs/DEEPSEEK41.md`). Coder-IQ1_M is unmeasured: INF KL ≈ 0.40 + 0.05 ≈ **0.45** on the Strata harness |
| Risks | the kept list was optimized under IQ2_XXS quant, not IQ1_M; IQ1_S makes up 83 of the expert tensors, and gfx906 IQ1_S kernel speed is unmeasured; download 120.7 GB (or ~57 GB of ranges) to `/` |

**B1b, intermediate.** Switch only the 21 layers with the largest saving to IQ1_M:
- layers 8, 11, 12, 14, 15, 17, 19, 22, 23, 24, 26, 27, 28, 31, 33–39;
- this saves 7.08 GB, which is exactly the fit (0 slack);
- use ~24 layers for 1 GiB of slack;
- quality lies between the baseline and B1.

### B2. Dense Q4_K on top of B1 (or of the baseline)

| Item | Value |
|---|---|
| What changes | `attn_q_b`, `attn_output_a`, `attn_output_b`, the shared experts and `engram_kv`: Q5_K → Q4_K, quantized from UD-Q8_K_XL shard 9 BF16. `output` and the Q8_0 / BF16 tensors are kept |
| Size | 4.419 GB × (1 − 144/176) = **−0.80 GB** |
| Bytes per token | B1 + B2: **6.61 GB** (−14 % vs baseline). Baseline + B2: 6.88 GB, but the baseline still overflows by 5.8 GiB |
| Speed | 6.61 / 135 = 49 ms + 1 → **≈20 t/s** (+12 % over B1). If the MI50 is issue-bound, Q4_K (no high-bit plane) may gain more than the byte ratio |
| Quality | **Weakest evidence.** Plain ggml Q4_K replaces GSQ-optimized Q5_K. The only Q4_K-dense release (aaa2015) publishes no KL. The dense trunk drives every token |
| Risks | the `--dense-override` trap (write a new GGUF instead); without an imatrix, Q4_K loses more. **Gate it:** KL vs the baseline on the test harness, plus the agent/code domains |
| Cheaper variant | Q4_K on the shared experts only (0.97 → 0.80 GB): about −0.18 GB per token for less risk |

### B3. Agentic kept list (same size and speed as the baseline or B1)

| Item | Value |
|---|---|
| What changes | Replace ISTA's coldest ~16 experts per layer (by kaushikvira's agentic `rank.bin`, `dsv41-expert-hotness-80346f.json` trim lists) with the hottest agentic experts ISTA dropped. ISTA kept only 62 % of the hottest-quarter agentic pairs |
| Size, bytes per token | unchanged (72.12 GB / 7.69 GB, or B1's 63.4 / 7.42) |
| Download | **≈5.5 GB** of ranges (IQ2_XXS) or 4.8 GB (IQ1_M) |
| Quality (E) | cliecy, same 192 budget: 176 domain + 16 general experts vs 192 domain-only gave overall KL 1.080 → **0.398** and top-1 70.0 → 81.8 %, with in-domain code KL unchanged (0.192 → 0.186) ([V6e card](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-V6e-codezh-reap176gen16-IQ2XS-GGUF)). zephel01: selection data decides out-of-domain behaviour (the Coder answered Japanese prompts in Chinese) |
| Risks | `rank.bin` is another author's calibration (E). The RCO joint optimum is broken. Needs an A/B on agent traces (KL + task) against the baseline |

### Not recommended now

- **Coder-IQ2_XS slice** (+quality: unpruned KL 0.109 vs 0.171). Experts 74.53 GB + 6.08 = 80.6 GB, 8.0 GB/token: it
  overflows by about 14 GiB.
- **Dense Q6_K** (Unsloth-style). +0.94 GB/token, so −11 % speed.
- **Every 384-expert published set.** None can be GPU-resident here.

### Order

1. **B1**: the biggest speed step, because it removes the overflow tier; quality evidence is moderate.
2. **B3**, on B1's bytes: a quality step for agent work at zero speed cost.
3. **B2**: only if its KL gate passes.

Every step is one change, gated by the logits/KL harness (`results/dsv41-test-harness-80346f.md`) against the
baseline. That needs GPU time from the STATUS owner.
