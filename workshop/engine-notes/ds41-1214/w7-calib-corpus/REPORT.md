# REPORT: Balanced 5-Domain RAZOR Calibration Corpus and Router-Only Scorer (DeepSeek-V4.1-Flash-1214)

Work dir: `/srv/dev-bulk/builds/vj-ds41-1214/w7-calib-corpus` (all writes stayed here; the checkpoint, the tiny fixture and the w2 scorer were read only).
Safety: CPU and Python only. No access to `/dev/kfd`, `gpuq` or `rocm-smi`.

## Status

| Item | Status |
|---|---|
| Calibration corpus (`calib_ds41_5domain.jsonl`, `calib_tokens.npy`) | Built and verified: **PASS** (scrub, spans, domain alignment, exact re-tokenization) |
| Scorer (`scorer/score_ds41_from_calib.py`) | Built. End-to-end on `tiny-ds41-1214`: all self-checks pass |
| Real-format checks on 1214 | Partial run done on blocks 0-4 (all 5 complete on disk): FP4 energy matches naive dequantization on real `I8` experts (24/24, relative error 0); gate mass sums to 1.0 per block; both keep outputs written; peak RSS 393 MB, 1,495 s. Full 40-block run **not yet run** (see Blocker) |
| Full scoring run on 1214 | **Blocked on download.** 7 of 48 shards on disk; shards 3-7 (needed for blocks 0-4) are still short; all 48 need about 9.5 h at the current 13.3 MiB/s |

## Blocker

The 1214 download is still running (`w1-download/download_progress.log`: 31.9 GB of 510.3 GB, ETA ~9.5 h, 2 of 48 files complete). The scorer refuses to read a shard shorter than its header (`Index.truncated`), so it fails loudly rather than producing a wrong ranking. An earlier run hit this exactly, which is why the guard exists.

## 1. Corpus

Files (in the work dir):

- `calib_ds41_5domain.jsonl`: 200 conversations, one per line: `id`, `domain`, `domain_id`, `thinking_mode`, `messages`, rendered `prompt`, `token_start`, `token_len`, `turns`.
- `calib_tokens.npy`: int32 token ids, all conversations concatenated (77,073 ids).
- `calib_domains.npy`: uint8 domain id per token (0-4, aligned with the tokens).
- `calib_meta.json`: counts.

Construction (`tools/build_corpus.py`, seed 1214):

- Rendering uses the checkpoint's own `encoding.py`, copied unmodified to `ref/encoding_ds41_1214/` (sha256 `bd194ea0...`). `thinking` mode for the math domain, `chat` otherwise. Tool schemas go in the system turn using the checkpoint's DSML format.
- Tokenization uses `tokenize_prompt()` with the checkpoint's `tokenizer.json` through the `tokenizers` library from the existing `hfconvert` venv (run with `-I`). Control tokens keep their IDs: `<｜User｜>` = 128803, `<｜Assistant｜>` = 128804, `<think>` = 128821.
- 40 conversations per domain (20% each by count): 32 single-turn and 8 multi-turn (3 to 5 turns), chaining same-domain exchanges.

| Domain | Conversations | Multi-turn | Tokens | Share of tokens |
|---|---:|---:|---:|---:|
| repo_coding (Python stdlib functions, bug-fix diffs in C++/HIP/Rust/TS/Python, rename diffs) | 40 | 8 | 22,359 | 29.0% |
| terminal_devops (git rebase/reflog/bisect, cmake, ninja link, hipcc arch, systemd, disk) | 40 | 8 | 12,397 | 16.1% |
| math_reasoning (Cramer, Gauss-Jordan, product rule, integrals, counting, eigenvalues, dice, induction; with `reasoning_content`) | 40 | 8 | 8,300 | 10.8% |
| tool_json (parallel tool calls, retry after error, invoice extraction, plans) | 40 | 8 | 27,514 | 35.7% |
| general_prose (summaries, bullets, explanations, translations DE/FR/ES/JA/ZH, email) | 40 | 8 | 6,503 | 8.4% |
| **Total** | **200** | **40** | **77,073** | |

Verification (`tools/verify_corpus.py`): **PASS**.

- Secret and personal-path scrub over every prompt and message: 0 hits (patterns: AWS/GitHub/OpenAI/Slack keys, private-key blocks, bearer tokens, credential assignments, emails other than `example.com`, IPv4, and workstation paths, usernames and project names). Two of my own templated paths were found by this scan and replaced with generic ones.
- Spans contiguous, domain ids aligned with every token.
- 29 sampled conversations re-rendered with `encoding.py` and re-tokenized with `tokenize_prompt`: 0 mismatches.
- All IDs < 129,280.

Known limitations of the corpus (please weigh these):

- **Vocabulary coverage is thin:** 3,237 unique token IDs, 2.5% of the 129,280 vocab. Content is code, shell, math and JSON heavy with a small English and multilingual prose share. That is enough for a reproducible, structural ranking, but not for covering the vocab. A broader corpus is the main lever for stronger calibration.
- **Token shares are not 20% each.** Balance is by conversation count (40 each). The scorer weights each domain equally, so token-length differences don't bias the ranking. Math and prose are short per turn.
- Content is generated (templated plus stdlib snippets), not real chat logs. It is representative of the domains, not a sample of real user traffic.

## 2. Scorer (`scorer/score_ds41_from_calib.py`)

What it computes, per MoE block L and expert e:

- **Gate mass (token-calibrated, balanced):** routing probability per domain, using the checkpoint's own router (`ffn.gate.weight`, `scoring_func` = sqrtsoftplus, correction bias `ffn.gate.bias` with `bias_vl` deliberately excluded, top-6 by biased score, weights from unbiased activations). Each domain's mass is normalized over its tokens, then the five domains are averaged with equal weight.
- **Energy (weight-only, exact):** `sqrt(||w1||_F^2 · ||w3||_F^2 · ||w2||_F^2)`. For packed FP4 with E8M0 block scales it uses a 256-entry byte lookup, so no dequantized copy is built. Verified against naive full dequantization.
- **Score:** `gate_mass · (energy / max_energy)^energy_weight` (default 1), ranked descending. Same `vj-expert-score` v1 schema as the w2 scorer, so `vj_fp8_pack --expert-keep-list` consumes it unchanged.

**Proxy (stated, important):** the router is driven by the token embedding passed through the layer's own `ffn_norm`, not by the post-attention residual stream of each layer. Capturing real hidden states needs the model running forward, which is out of scope for this offline CPU tool. This means gate mass reflects embedding geometry through each layer's router, so it will differ from a true calibration. The output `mode` is `calibration` as the w2 format requires, and `model.vjscore.meta.json` records the proxy explicitly.

Memory and I/O: the safetensors headers are read once. Payloads are read per tensor, shard by shard. RAM holds only gates, biases, norms and embedding rows for the corpus's unique tokens. Measured peak RSS on the tiny fixture: 55 MB. Expected on 1214: about 0.5 to 1 GB (gates ~315 MB, embedding rows ~66 MB for 3,237 ids).

Outputs: `<out>.keepN.vjscore` per requested size (one ranking, one pass), plus `<out>.meta.json`. With `--keep-fraction 5/12,1/2` the outputs are `model.keep160.vjscore` (Recipe B, 384 → 160) and `model.keep192.vjscore` (Recipe A, 384 → 192).

Modes: `--validate-only` reports which blocks are complete on disk, shard-by-shard. It exits 2 while any declared block is incomplete.

## 3. Validation

Tiny fixture (`tiny-ds41-1214`, read only, 2 blocks, 24 experts, vocab 512):

- Full run with `--oov mod` (corpus ids folded to 0..511, which is lossy and only for the fixture): OK, 77,073 tokens, 48 slots, 1.3 s, 55 MB RSS.
- `scorer/test_score.py`: **all checks pass**.
  1. FP4 energy (144 matrices) matches naive full dequantization exactly.
  2. Schema matches the w2 `vj-expert-score` v1 layout.
  3. Keep lists are the top-scored prefix of the ranking.
  4. Two runs are byte-identical (sha256).

Real checkpoint (partial):

- Header-level validation: names, shapes and dtypes resolve. Embedding `embed.weight` BF16 `[129280, 5120]`. Routers BF16 `[384, 5120]`, bias F32 `[384]`, norms BF16 `[5120]`, experts `I8` packed FP4 with `F8_E8M0` scales (`[2304, 2560]` + `[2304, 160]` and `[5120, 1152]` + `[5120, 72]`), block size 32.
- FP4 energy on 24 on-disk real experts equals naive dequantization (relative error 0).
- Partial real run on blocks 0-4 produced `scratch/real_partial/model.keep160.vjscore` and `model.keep192.vjscore` (5 blocks, not the 40 needed). Its output is a format and pipeline check only, not a usable pack input.
- Skipped until shards are complete: `test_score.py` checks 2-4 (they need every block's tensors; `test_score.py` still skips them while any shard is short).

## 4. Problems found in the reference scorer (`w2-pack-prep/src/tools/vj_expert_score_ds41.py`, read only, not modified)

These matter if anything downstream uses it on 1214:

1. **Silently scores zero blocks on the 1214 checkpoint.** Its layer scan keys on the substring `".layers."`. The 1214 tensor names start with `layers.` (0 of 96,085 index names contain `.layers.`), so it finds no router and no experts. It writes `n_layer: 0` without an error. Confirmed by checking the real index.
2. **Cannot read the real expert tensors.** `decode()` accepts only F32/F16/BF16/E4M3, and the 1214 experts are `I8`, so `tensor_norm_sq` exits with "unsupported dtype I8". Its FP4 path also keys on `E2M1` in the name and would use the packed shape incorrectly.
3. **Bias selection (by reading the code, not run):** `router_of` keeps the last name containing `bias` or `correction`. The 1214 router has both `gate.bias` and `gate.bias_vl`, so the wrong tensor can be chosen.
4. **Silent energy fallback:** `expert_norm` returns `1.0` when it finds nothing. Its existing `tiny-scores.json` has energy `1.0` for the first six experts of layer 0, which suggests that fallback is active there.
5. **Non-reproducible zero-shot probes:** the seed uses `abs(hash(domain))`. Python randomizes string hashing per process, so the probes differ between runs.

My scorer avoids all five: it matches on the exact `layers.N.ffn/mlp` roles, handles `I8` and `F4_E2M1` packed FP4 with logical width from the byte count, takes the exact bias names, fails rather than falling back, and seeds nothing from `hash()`.

## 5. Run on the real checkpoint (when all shards are on disk)

Check readiness first (exit 0 means all 40 blocks are complete):

```bash
cd /srv/dev-bulk/builds/vj-ds41-1214/w7-calib-corpus
nice -n 10 python3 -I scorer/score_ds41_from_calib.py $MNT/e/models-test/deepseek-v4.1-flash-1214 \
  --tokens calib_tokens.npy --domains calib_domains.npy --validate-only
```

Full scoring, one pass, both recipes:

```bash
cd /srv/dev-bulk/builds/vj-ds41-1214/w7-calib-corpus
nice -n 10 python3 -I scorer/score_ds41_from_calib.py $MNT/e/models-test/deepseek-v4.1-flash-1214 \
  --tokens calib_tokens.npy --domains calib_domains.npy \
  --keep-fraction 5/12,1/2 --out model.vjscore 2>&1 | tee scratch/score_full.log
```

Outputs: `model.keep160.vjscore` (Recipe B) and `model.keep192.vjscore` (Recipe A), plus `model.vjscore.meta.json`. Then run `python3 -I scorer/test_score.py $MNT/e/models-test/deepseek-v4.1-flash-1214` to execute all checks.

Estimated runtime: about 3 hours. Measured: the 5-block partial run (blocks 0-4, shards 1-12 on disk, with the download still running) took 1,495 s, so about 300 s per block; 40 blocks scale to roughly 3.3 h with the download competing for disk. Peak RSS measured 393 MB.

## 6. Open items

- Wait for the 1214 download to finish (shards 8-48 still short at 15:03; ETA several hours at the current rate). Then run `--validate-only` followed by the full command in section 5.
- Widen the corpus for vocab coverage (currently 2.5%) if the score needs to represent more of the vocabulary.
- Decide whether to fix or retire the reference scorer (`w2-pack-prep/src/tools/vj_expert_score_ds41.py`), since it currently produces no output for 1214.

## Files

- `calib_ds41_5domain.jsonl`, `calib_tokens.npy`, `calib_domains.npy`, `calib_meta.json`
- `tools/build_corpus.py`, `tools/verify_corpus.py`
- `ref/encoding_ds41_1214/encoding.py` (unmodified copy)
- `scorer/score_ds41_from_calib.py`, `scorer/test_score.py`
- `scratch/` (probes, validation logs, tiny outputs, self-test outputs)
