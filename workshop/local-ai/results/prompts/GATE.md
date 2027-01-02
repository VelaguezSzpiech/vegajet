> SUPERSEDED 2026-11-09 (ornith-loop-1109): the procedure below is historical. Text/character prefix comparisons are not token agreement and do not implement teacher forcing. Use the `tokens.json` schema and CLI in `scripts/compare_tokens.py`. Missing emitted token IDs, finish metadata or teacher-forced predictions now fails closed. No existing saved reference bundle satisfies this contract. No new llama speed tests are authorized (docs/DECISIONS.md).

# Correctness gate procedure (before any Strata speed number)

1. Reference: `scripts/ornith-arm-llama.sh ref 4096 --n-cpu-moe 22 -t 16` -> R1/R2/R3 in
   `run/ornith-llama-ref-4096/`, greedy (`temperature 0`), 256 tokens.
2. Candidate: `scripts/ornith-arm-strata.sh gate 4096` -> `run/ornith-gate-4096/`.
3. Also run `correct-1..3.txt` through both engines at short context (they are the fixed,
   semantic-failure-sensitive prompts; the 4K corpus turn is a speed/reference row).
4. Compare with `scripts/compare_tokens.py <ref.txt> <cand.txt>` (text mode is the default and is sufficient for
   a gate: greedy decode is deterministic, so identical text implies identical tokens. Use `--tokens` only when
   both engines expose a tokenizer endpoint - the Strata `serve` path does not, so text mode is the rule here):
   - `first_divergence` = character index and the token window around it,
   - `prefix_ratio` = matched prefix / shorter length,
   - report both; a divergence beyond the first 32 tokens is a FAIL for a speed claim.
5. Record in `results/ornith-gate-result.json` and message 61057d with the first divergent
   token and the agreement rate. **A mismatch blocks every Strata speed row.**
