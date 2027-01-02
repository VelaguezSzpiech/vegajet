# FoldLab | VegaJet raw single-token decode

**First experiment to take forward: redistribute vocabulary rows, not just bits.** One saved CPU prompt (p03, 48 steps), full Hy4 vocabulary. No new GPU runs, engine changes, prefill, speculative tokens or speed claims. Two identical release replays. See entries.md for the two index additions and rejection notes.

## Vocabulary head — release/head.log

The search is inspired by filter/refine maximum inner product search, not a replication of a paper kernel.[2][5] The new comparison is rank-local seeding and placement. Read Wave 10 step 1 Q8 shapes (40,320 / 40,288 / 40,224); simulate contiguous token IDs versus stable sort by ID modulo three, then cut at the **same** widths. Layout is simulated, not established by the trace. Pack rows physically in this order; map winners back to original IDs before tie-breaking. Keep the existing final max exchange, no global seed exchange.

For each rank score all rows using symmetric low-bit weights with half scales per 32. Re-evaluate the highest proxy row using the original Q8 weights. Keep each row whose proxy plus radius meets the larger of that score and the best lower bound. Radius = residual row L2 norm rounded upward to FP32 × input L2 norm + 1e-8. Cauchy–Schwarz bounds the real dot error. For validation only, compute every reference score, check every interval and check that all local winners survive. The reference uses dequantized Q8 weights and block-rounded inputs with double scales and FP64 accumulation. Reference greedy IDs matched all 48 saved CPU logits argmaxes. This does **not** certify native rounding, FP32 reductions or model quality across prompts.

| Proxy | Global proxy-only misses | Contiguous worst rank mean / worst step | Striped worst rank mean / worst step |
|---|---:|---:|---:|
| Q2 | 4 | 1.3027 / 1.3027 | 1.3027 / 1.3027 |
| Q3 | 3 | 1.3947 / 1.4204 | 1.0395 / 1.4203 |
| Q4 | 3 | 0.7190 / 1.3789 | 0.5500 / 0.8675 |
| Q5 | 2 | 0.6565 / 0.6839 | 0.6534 / 0.6562 |
| Q6 | 0 | 0.7710 / 0.7720 | 0.7709 / 0.7711 |

Ratios to same-rank dense Q8 head bytes. Worst step is max over ranks and steps; worst rank mean is max of per-rank means. Charge packed proxy, scales, 4 B norm and 16 B score/bound traffic per row, 3,264 B Q8 + 8 B per survivor and extra seed. Use ranks/striped, not the global diagnostic ratio. No cache, padding, activation, reductions, remap or launch costs. Rank 0 Q4 extra persistent storage 69.83 MB alongside original. Q5 has a better tail. Q3 does not help every shard. Next: independent prompts, near ties, native error guard, preserve original-ID ties, verify same row ordering for any tied embeddings and fall back for full logits/sampling. Only then time against dense with rechecks included.

## Other experiments

* **release/router.log** — Inspired by lossless exponent coding, but a separate fixed nibble design.[6] Per matrix choose the most populated consecutive 15 exponents; encode sign and mantissa unchanged, nibble 15 escapes to a byte stream. Check every weight after unpacking, including that original FP32 low halves vanish. 24.92% smaller than BF16 across 41 matrices before TP, not additive to previous FP32 savings. Counts include one base byte and four modeled offset bytes per row; the probe decodes sequentially, not by random-access index. Keep FP32 bias and ordered reductions. Reject if prefix counting/exception loads lose to plain BF16.
* **release/folds.log** — Tensorizing dense maps motivates the two-core matrix train test.[1] Rearrange into paired outer and inner modes; use the Gram eigenvalues to price the best rank-r sum of Kronecker products. Five complete gate tensors × four splits, including head grouping. Same scalar cost for factors and weights. Even the best half-size fit loses 63.91% in relative Frobenius norm; 99% squared energy costs at least 98.45% of entries. Rank-one control and shuffled control separated. Not a test of retraining or all tensor networks.
* **release/sparse.log** — Inspired by activation sparsity, not a reproduction of sparse training.[4] Rank blocks by squared norm on real gated vectors. Sample every 16th output row across 42 layers. At 12.5% removal median relative L2 output error 8.90%, p95 25.02%; none removable by exact zero test. These are local projections, not perplexity. Summary columns: fraction skipped, median, p95, max, count over 5%.
* **release/ledger.log** — Compare shared vs replicated factors, distinct from latent attention absorption.[3] See core/vm_lower_hy4.cpp:190–208 at 846b9c5. The single-expert 0.667× shortcut incorrectly repeats the shared cost. With n active, compare n·1536·3072 against n·1536² + 1536·3072. Quantization after combine also prevents a simple exact reassociation. No per-format byte claim.

## Replay and provenance

Python 3 + NumPy (tested 2.5.4), default fixture paths in fixture.py, adapted from the earlier independent pack. Override HY4_DIR (two shards), VJ_TRIALS (Neon trials), ACTS (Opus CPU run1). Weights and prompt data not included. Log hashes cover GGUF headers, raw JSONL trace and ordered decoded arrays per probe, not full shards. Run in extracted directory:

```sh
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 -m unittest -v && python3 lab.py check && diff -qr release check
```

Queries used: `site:arxiv.org tensorizing neural networks tensor train Novikov`; `site:arxiv.org exact maximum inner product search quantization bounds pruning top k RaBitQ`; `site:arxiv.org DeepSeek V2 latent attention absorption`; `site:arxiv.org lossless compression BF16 exponent LLM weights ZipNN`; `site:arxiv.org Deja Vu contextual sparsity LLM inference activation sparsity PowerInfer`; `site:arxiv.org exact top k quantization filtering inner product bounds pruning reranking`.

## Sources

[1] https://arxiv.org/abs/1509.06569
[2] https://arxiv.org/abs/2411.05239
[3] https://arxiv.org/abs/2405.04532
[4] https://arxiv.org/abs/2310.17157
[5] https://arxiv.org/abs/2605.01708
[6] https://arxiv.org/abs/2603.17435