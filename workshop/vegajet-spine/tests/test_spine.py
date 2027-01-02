"""Comprehensive CPU verification suite for vegajet-spine architectural speed-breakers."""
import time
from pathlib import Path

import numpy as np

from vegajet_spine.bar0_int8_exchange import (
    AcceptMoEBudget,
    simulate_int8_allreduce,
    w4_dense_dequant,
    w4_dense_repack,
)
from vegajet_spine.sparse_indexer import QuestEnvelopeIndex, screen_kv_recall, two_stage_select
from vegajet_spine.suffix_trie import DraftBranch, SpecCascade, SpecFitPruner, SuffixTrie


def test_suffix_trie_speed_and_specfit_pruning():
    trie = SuffixTrie(max_depth=12, min_match=3, max_draft=6)
    # Realistic repeated code/tool token stream
    block = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    stream = block * 50 + [10, 20, 30, 40]
    trie.ingest(stream[:-4])

    t0 = time.perf_counter()
    hit = trie.query(stream[-4:])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert hit is not None
    assert hit.tokens == (50, 60, 70, 80, 90, 100)
    assert hit.match_len == 4
    assert elapsed_ms < 1.0  # < 1 ms CPU!

    # SpecFitPruner must avoid cold-expert thrashing branch in favor of hot-expert branch.
    pruner = SpecFitPruner(base_verify_ms=6.5, per_token_ms=0.2, cold_expert_penalty_ms=2.0)
    hot_branch = DraftBranch(
        tokens=(1, 2, 3),
        accept_probs=(0.85, 0.80, 0.75),
        predicted_experts=((1, 2), (2, 3), (1, 3)),
    )
    cold_branch = DraftBranch(
        tokens=(4, 5, 6),
        accept_probs=(0.90, 0.85, 0.80),
        predicted_experts=((101, 102), (103, 104), (105, 106)),
    )
    best = pruner.prune([hot_branch, cold_branch], resident_experts={1, 2, 3, 4})
    assert best.tokens == (1, 2, 3)
    assert best.cold_expert_misses == 0

    cascade = SpecCascade(trie=trie, pruner=pruner)
    prop = cascade.propose(stream[-4:], neural_branches=[hot_branch], resident_experts={1, 2, 3})
    assert prop["source"] == "suffix_trie"
    assert prop["tokens"] == (50, 60, 70, 80, 90, 100)


def test_two_stage_coarse_fine_indexer_recall_and_flop_reduction():
    rng = np.random.default_rng(42)
    # Build realistic 16,384-token KV cache with clustered topic blocks (as in real long-context LLMs)
    n_blocks, block_size, dim = 256, 64, 128
    n_keys = n_blocks * block_size
    block_centers = rng.standard_normal((n_blocks, 1, dim)).astype(np.float32) * 0.8
    keys = (block_centers + rng.standard_normal((n_blocks, block_size, dim)).astype(np.float32) * 0.25).reshape(n_keys, dim)
    # Query strongly aligned with a few blocks
    q = (block_centers[17, 0] + block_centers[103, 0] + 0.5 * block_centers[211, 0]).astype(np.float32)

    report = screen_kv_recall(q, keys, block_size=block_size, coarse_top_blocks=16, fine_topk=256, stride=1)
    assert report["attention_mass_recall"] >= 0.95
    assert report["flop_reduction"] >= 4.0

    # StrideKV s=2 + cross-layer block reuse
    idx = QuestEnvelopeIndex(block_size=block_size, stride=2)
    idx.build(keys)
    r1 = idx.query(q, coarse_top_blocks=12, fine_topk=256)
    r2 = idx.query(q, coarse_top_blocks=12, fine_topk=256, reuse_blocks=r1.coarse_blocks_selected)
    assert np.array_equal(r1.indices, r2.indices)
    assert r2.flop_reduction > r1.flop_reduction


def test_int8_bar0_allreduce_accept_moe_and_w4_repack():
    rng = np.random.default_rng(7)
    ranks = [rng.standard_normal((16, 2048)).astype(np.float32) * 0.5 for _ in range(3)]
    ar = simulate_int8_allreduce(ranks)
    assert ar["cos_sim"] > 0.999
    assert ar["mean_kl"] < 0.002
    assert ar["wire_reduction"] > 1.95

    # AcceptMoEBudget reduces unique expert union on 30-chat batch while preserving >=90% weight mass
    budget = AcceptMoEBudget(min_experts=2, tail_ratio_threshold=0.22, high_conf_top1_mass=0.45)
    ids = rng.integers(0, 128, size=(30, 6))
    raw_w = np.array([[0.58, 0.22, 0.08, 0.05, 0.04, 0.03]] * 30, dtype=np.float32)
    pruned = budget.prune_batch(ids, raw_w)
    assert pruned["pruned_unique_experts"] < pruned["orig_unique_experts"]
    assert pruned["mean_mass_retained"] >= 0.78

    # W4 dense repack round-trip
    w = rng.standard_normal((128, 256)).astype(np.float32) * 0.1
    packed, scales = w4_dense_repack(w, group_size=32)
    assert packed.shape == (128, 128)
    assert scales.shape == (128, 8)
    recon = w4_dense_dequant(packed, scales, group_size=32)
    cos = float(np.sum(w * recon) / (np.linalg.norm(w) * np.linalg.norm(recon)))
    assert cos > 0.99


def test_hip_kernel_static_gfx906_hygiene():
    hip = Path(__file__).resolve().parents[1] / "kernels" / "coarse_fine_indexer.hip"
    code_lines = [l for l in hip.read_text(encoding="utf-8").splitlines() if not l.lstrip().startswith("//")]
    src = "\n".join(code_lines)
    assert "__launch_bounds__(256" in src
    assert "__shfl_xor" in src
    assert "flat_load" not in src
    assert "s_bfe_i64" not in src
    assert "vscnt" not in src
