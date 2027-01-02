# VegaJet Spine (`vegajet-spine`)

Shared Layer 1 + Layer 2 architectural speed-breakers for 3× AMD MI50 (`gfx906`), kept cleanly isolated from live/active engine branches (including Nano).

## Modules

1. **`vegajet_spine.suffix_trie`** — 0 ms CPU `SuffixTrie` cascade + `SpecFitPruner` cache-residency subtree pruning for offloaded MoE speculative verification (pairs directly with `/srv/dev/projects/torchspec-vegajet`).
2. **`vegajet_spine.sparse_indexer`** + **`kernels/coarse_fine_indexer.hip`** — Shared Two-Stage Coarse-to-Fine 1M Sparse Indexer using Quest channel-wise `[k_min, k_max]` envelopes + `StrideKV (s=2)` + cross-layer block reuse + CPU recall/FLOP screener (`coarse_fine_indexer.hip` compiled for `gfx906` and verified via `vj_strict_gate.py`: `14/11 VGPR`, `0` spills, `0` LDS, 6-wave).
3. **`vegajet_spine.bar0_int8_exchange`** — Shared INT8 per-row BAR0 AllReduce verifier (`2×` wire reduction, `KL < 0.002`), `AcceptMoEBudget` confidence-gated top-k expert tail pruning for 10–30 chat batches, and load-time W4 group-32 dense repacking.
4. **`vegajet_spine/spine_manifest.yaml`** — 3-Layer Central VegaJet Spine architecture contract gated by the `≥90%` Qwen4 stop-test.
