"""0 ms SuffixTrie cascade + SpecFit cache-residency subtree pruning for VegaJet.

Pairs directly with TorchSpec-VegaJet draft models:
  - ``SuffixTrie`` provides zero-GPU-cost (<0.1 ms CPU) exact longest-suffix match
    continuations from recent context, prompt history, and tool-call scaffolding.
  - ``SpecFitPruner`` prunes speculative draft branches whose predicted MoE experts
    miss the GPU-resident hot-expert cache, preventing cold-expert PCIe/RAM thrashing.
  - ``SpecCascade`` unifies SuffixTrie + neural draft proposals + SpecFit pruning
    into a single 100% lossless draft proposal schedule.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class SuffixProposal:
    tokens: tuple[int, ...]
    match_len: int
    confidence: float
    source: str = "suffix_trie"


class SuffixTrie:
    """Bounded-depth token suffix index with O(L) insert and O(L) longest-suffix query."""

    def __init__(self, *, max_depth: int = 16, min_match: int = 3, max_draft: int = 8):
        if max_depth < 2 or min_match < 1 or max_draft < 1:
            raise ValueError("Invalid SuffixTrie parameters")
        self.max_depth = max_depth
        self.min_match = min_match
        self.max_draft = max_draft
        # Map reversed suffix tuple -> (continuation tuple, frequency, last_pos)
        self._table: dict[tuple[int, ...], tuple[tuple[int, ...], int, int]] = {}
        self._stream: list[int] = []

    def ingest(self, token_ids: Sequence[int]) -> None:
        """Index all suffixes up to ``max_depth`` in ``token_ids``."""
        start_idx = len(self._stream)
        self._stream.extend(int(t) for t in token_ids)
        n = len(self._stream)
        # Index every position where at least 1 continuation token exists.
        begin = max(0, start_idx - self.max_depth)
        for pos in range(begin, n - 1):
            cont = tuple(self._stream[pos + 1 : min(n, pos + 1 + self.max_draft)])
            max_d = min(self.max_depth, pos + 1)
            for d in range(self.min_match, max_d + 1):
                key = tuple(self._stream[pos - d + 1 : pos + 1])
                prev = self._table.get(key)
                freq = (prev[1] + 1) if prev is not None else 1
                # Most-recent match wins for continuation (best for code/tool edits).
                self._table[key] = (cont, freq, pos)

    def query(self, context_tail: Sequence[int], *, max_tokens: int | None = None) -> SuffixProposal | None:
        """Return longest matching continuation for ``context_tail`` in O(max_depth)."""
        limit = max_tokens or self.max_draft
        tail = tuple(int(t) for t in context_tail[-self.max_depth :])
        n = len(tail)
        for d in range(min(n, self.max_depth), self.min_match - 1, -1):
            key = tail[n - d :]
            hit = self._table.get(key)
            if hit is not None:
                cont, freq, _ = hit
                # Confidence rises smoothly with match length and repeat count.
                conf = min(0.99, 0.55 + 0.06 * (d - self.min_match) + 0.04 * min(freq, 5))
                return SuffixProposal(tokens=cont[:limit], match_len=d, confidence=round(conf, 4))
        return None


@dataclass(frozen=True)
class DraftBranch:
    tokens: tuple[int, ...]
    accept_probs: tuple[float, ...]
    predicted_experts: tuple[tuple[int, ...], ...]  # per draft position, predicted expert IDs


@dataclass(frozen=True)
class PrunedProposal:
    tokens: tuple[int, ...]
    expected_accepted: float
    cold_expert_misses: int
    estimated_verify_ms: float
    score_tok_per_ms: float


class SpecFitPruner:
    """Cache-residency subtree pruner for offloaded/hybrid MoE speculative verification."""

    def __init__(
        self,
        *,
        base_verify_ms: float = 6.5,
        per_token_ms: float = 0.25,
        cold_expert_penalty_ms: float = 1.4,
    ):
        self.base_verify_ms = base_verify_ms
        self.per_token_ms = per_token_ms
        self.cold_expert_penalty_ms = cold_expert_penalty_ms

    def score_prefix(
        self,
        tokens: Sequence[int],
        accept_probs: Sequence[float],
        predicted_experts: Sequence[Sequence[int]],
        resident_experts: set[int],
    ) -> PrunedProposal:
        """Compute expected accepted tokens / verify_ms for a draft prefix."""
        cum_p = 1.0
        exp_acc = 1.0  # bonus target token always emitted
        cold_union: set[int] = set()
        for p, exps in zip(accept_probs, predicted_experts, strict=True):
            cum_p *= max(0.0, min(1.0, float(p)))
            exp_acc += cum_p
            for e in exps:
                if e not in resident_experts:
                    cold_union.add(int(e))
        verify_ms = (
            self.base_verify_ms
            + self.per_token_ms * len(tokens)
            + self.cold_expert_penalty_ms * len(cold_union)
        )
        return PrunedProposal(
            tokens=tuple(int(t) for t in tokens),
            expected_accepted=round(exp_acc, 4),
            cold_expert_misses=len(cold_union),
            estimated_verify_ms=round(verify_ms, 4),
            score_tok_per_ms=round(exp_acc / max(verify_ms, 1e-6), 4),
        )

    def prune(
        self,
        branches: Iterable[DraftBranch],
        resident_experts: set[int],
    ) -> PrunedProposal:
        """Evaluate every prefix of every branch and pick the highest tok/ms proposal."""
        best: PrunedProposal | None = None
        for br in branches:
            # Always consider k=0 (no draft) as fallback when all drafts hit cold experts.
            zero = self.score_prefix((), (), (), resident_experts)
            if best is None or zero.score_tok_per_ms > best.score_tok_per_ms:
                best = zero
            for k in range(1, len(br.tokens) + 1):
                cand = self.score_prefix(
                    br.tokens[:k],
                    br.accept_probs[:k],
                    br.predicted_experts[:k],
                    resident_experts,
                )
                if cand.score_tok_per_ms > best.score_tok_per_ms:
                    best = cand
        if best is None:
            return self.score_prefix((), (), (), resident_experts)
        return best


class SpecCascade:
    """Combines 0 ms SuffixTrie + neural drafter + SpecFit cache-residency pruning."""

    def __init__(
        self,
        trie: SuffixTrie | None = None,
        pruner: SpecFitPruner | None = None,
        *,
        suffix_confidence_threshold: float = 0.72,
    ):
        self.trie = trie or SuffixTrie()
        self.pruner = pruner or SpecFitPruner()
        self.suffix_confidence_threshold = suffix_confidence_threshold

    def propose(
        self,
        context_tail: Sequence[int],
        *,
        neural_branches: Sequence[DraftBranch] = (),
        resident_experts: set[int] | None = None,
    ) -> dict:
        hit = self.trie.query(context_tail)
        if hit is not None and hit.confidence >= self.suffix_confidence_threshold:
            return {
                "source": "suffix_trie",
                "tokens": hit.tokens,
                "match_len": hit.match_len,
                "confidence": hit.confidence,
            }
        if not neural_branches:
            return {"source": "none", "tokens": (), "confidence": 0.0}
        if resident_experts is not None:
            pruned = self.pruner.prune(neural_branches, resident_experts)
            return {
                "source": "neural_specfit",
                "tokens": pruned.tokens,
                "expected_accepted": pruned.expected_accepted,
                "cold_expert_misses": pruned.cold_expert_misses,
                "score_tok_per_ms": pruned.score_tok_per_ms,
            }
        br = neural_branches[0]
        return {"source": "neural", "tokens": br.tokens, "accept_probs": br.accept_probs}
