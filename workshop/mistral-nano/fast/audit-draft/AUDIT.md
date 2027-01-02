# Independent offline draft audit — §6B.3

**P0: 0 · P1: 1 · P2: 2.** Do not rank EAGLE against MTP or DFlash2 from this evaluator yet. Existing correctly captured mixer inputs can be reused; the blocking error is in Python fusion, not the capture layout.

Scope: `/srv/dev/projects/m5n-fast/tools/m5n/` — `fast_drafts.py` (SHA-256 prefix `839baa2d0c03`), `m5n_fast_capture.inc` (`eb2cfa6ff309`), `m5n_fast_offline.inc` (`4aad7e0343ba`), `vj_m5n_engine.cpp` (`663e684c5797`). Static capture review and small CPU oracles only. No GPU execution, large-model inference, real continuation acceptance, timing or port-speed claim.

## Findings

### P1 — EAGLE skips unit RMS normalization of both intermediate taps

`fast_drafts.py:163–164` sends taps 0 and 2 directly into `mtp_fc_3tap`. They are **learned-gain mixer inputs**, not the unit-RMS rows stored in the EAGLE training set. `vj_m5n_engine.cpp:1713–1720,2478–2490,2559,2804` produces/copies `s.h` with `attn_norm`; `m5n_fast_capture.inc:10–35` does not apply another normalization. That is correct for DFlash2.

The distinction is upstream of the trainer. In [spark.cu 81b34206 model.cu](https://github.com/andginja/spark.cu/blob/81b34206/src/model.cu#L9653-L9660), the capture kernel at lines 171–206 multiplies each intermediate `d_normed_` row by `rsqrt(mean(x²)+eps)` **again**, without a gain. [model.hpp](https://github.com/andginja/spark.cu/blob/81b34206/src/model.hpp) defines `{2,20,39}`. [Training lines 694–703](https://github.com/andginja/spark.cu/blob/81b34206/tools/train_eagle3_v10_crown.py#L694-L703) consequently normalize only the last tap at fusion, retaining the original last tap as residual. Reading just `fuse_3tap` misses the preprocessing.

`audit.py` intercepted the actual `Eagle.predict` front input with constant tap rows 2, 4, 3 and a sum projector: **10.0 observed vs 5.999998 expected**. The two local GGUF gain vectors have RMS 0.55445 and 0.95605 (not activation statistics). The mismatch changes the relative feature contributions before the linear projection; later `mtp_norm_h` cannot generally undo it. Acceptance impact is not measured.

**Fix:** only in `Eagle.predict`, concatenate `norm(taps[i,:-1], eps=self.eps)` for `i in (0,2,5)` and keep **unmodified** `taps[5,:-1]` as the additive residual. Do not normalize the shared capture in place. Add a scale-sensitive fusion regression and rescore EAGLE before comparing drafts.

### P2 — malformed MTP data can earn credit

`fast_drafts.py:31–53,323–325` checks record shape, finiteness and target continuity but casts unvalidated predictions to integers. With next token 4, a logged prediction of **4.9** earned one acceptance. IDs −1 and 262144 and a negative duration also passed. Position origin and the terminal target are truncated via `int` too. Validate all positions and token columns as integers before conversion, all tokens in `[0,262144)`, durations nonnegative, and require at least one captured prompt row for EAGLE. Negative controls for wrong anchor, wrong next token, broken position and NaN were rejected correctly.

### P2 — distinguish suffix-only draft history from full-window evaluation

`m5n_fast_offline.inc:20–49` opens capture for the uncached question and continuation, not the restored document. The target sees the document; the Python drafters do not have its prior KV rows. With Q question rows the first DFlash anchor has `min(Q,2047)` context keys and EAGLE has Q shifted pairs including the anchor. MTP uses its restored history. This is disclosed in the module docstring, not in each result. Report Q and the cache policy with acceptance. Do not present these as warm full-window results; if the intended DFlash port restores its full window, supply the preceding readouts or measure that difference separately. This is not a label leak or evidence of any particular acceptance loss.

## Checks that passed

- **Readouts and trace alignment.** Counting one mixer plus each nonempty FFN gives block→layer `3→5, 12→21, 21→38, 22→39, 32→57, 40→72`; GGUF mappings confirm all five mixer norms. EAGLE post-block 2/20 corresponds to mixer inputs 3/21, not target layers 3/21. DFlash uses slots `[0,1,3,4,5]`. Slot 5 is the normalized `head_in`, not a residual stream. Both prefill and scalar paths capture before reuse, skip negative MTP indices, check the five-bit mask and flush after completion (`vj_m5n_engine.cpp:3295,3448`). No hardware copy/ordering claim.
- **MTP.** 255 rows of `position, anchor, 7×(prediction, margin, ms), next` match the reader. Each start uses previous target hidden plus the current token, then recursive draft hidden/token. Only the real anchor goes to `step_rows`. The 2048-slot ring with 128-row window leaves room for six speculative future writes. Trace reconstruction appends the last target exactly once.
- **EAGLE beyond fusion.** Header: 26 tensors including seven qscale companions; trainer export emits BF16 weights separately. Shifted `(state[t−1], token[t]) → token[t+1]`, causal prefix plus live branch KV, attention scale 1/16, shortcut before attention, shared FFN after attention and normalized feedback agree with training lines 753–852, 891–928. Local metadata: 512 experts, score-space bias, top 10, sigmoid weights renormalized to 3.16. Per-expert oracle checked both bias spaces, latent projection, clamped ReLU², mixing before routed norm/up and separate shared output. Distinct-token test covered mixed pruning and all seven depths.
- **DFlash2.** [Checkpoint config](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2/blob/main/config.json) and [card](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2) specify causal block 16, mask 999, five SWA layers, 16:2 GQA, head 128, theta 10000, epsilon 1e−6, rank 256 and top 32; these override generic NeMo defaults. Header: 81 tensors, all five layer layouts consistent. Compared [NeMo convolution, selector and decoder](https://github.com/NVIDIA-NeMo/Automodel/blob/main/nemo_automodel/components/speculative/dflash/draft_qwen3_dflash2.py) lines 77–189, 236–323, 421–443, 619–653. Pre/post dynamic coefficients come from the normalized sublayer input, groups of 16, predecessor zero-padded per block. Split-half rotary matched complex arithmetic. Target positions strictly precede anchor; distance 2047 included, 2048 excluded; block positions through self only. Common relative origin preserves RoPE differences. Output drops anchor; predecessor starts at anchor then follows chosen candidate. All 3,825 synthetic decisions matched an independent walk, 3,031 differing from unary-only.
- **Acceptance.** 50 randomized chain tests matched scalar prefix scans including right censoring. 50 exhaustive three-way, four-depth tree rankings matched the heap through 30 rows, including wrong-root negatives. Anchor costs row 1, each node one more; no truth-based expansion. `by_depth` counts overlapping starts, not committed tokens per round. For speed replay advance by `1 + accepted` capped by remaining outputs, not the mean over every start. No §6B speed selection was audited.

## Evidence and reproduction

Reviewed `../draft-cpu-probe.py` and `../draft-cpu-probe.log`. Their finite-output smoke tests, all-zero EAGLE labels, bypassed recurrent MoE and synthetic candidate IDs do not establish numerical fusion or selector parity. Did not rerun the large-weight probe. `audit.py` reads only headers, GGUF metadata and two small gain vectors from real weights; all forward math is synthetic. `indices.py` runs extracted DFlash input/mask/selector statements and the actual EAGLE loop with controlled projections. `audit.log` and `indices.log` contain the observations. The fusion test asserts reproduction of the current defect, not conformance.

From this folder, run each script with `TMPDIR="$PWD/tmp" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /srv/dev/opt/venvs/ds41-ref/bin/python -B SCRIPT.py`.

VERDICT: FAIL
