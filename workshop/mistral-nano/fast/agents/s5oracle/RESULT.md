# Track 5 Independent CPU NumPy Audit — RESULT

## Status
PASS (`ok=True`, `complete=True`, `35/35` captures, `8/8` base-vs-think pairs, `9/9` synthetic unit/negative tests).
Strictly offline CPU-only (`VJ_ALLOW_GPU=0`), NumPy + Python stdlib only, no builds, no GPU/gpuq, no edits outside `/srv/dev-bulk/builds/m5n/fast/agents/s5oracle`.
No raw text or token IDs appear in logs, JSON reports, or this summary. No performance claims.

## Deliverables (all under `/srv/dev-bulk/builds/m5n/fast/agents/s5oracle`)
- `audit_s5_captures.py` — Standalone CPU NumPy auditor for `VJN5CAP1` captures emitted by `/srv/dev/projects/m5n-fast/tools/m5n/m5n_spec_capture.inc`, implementing invariants from `m5n_concise.hpp` (`34/35/2` thought gating), `m5n_arena.hpp` (`1048576` slot-0 bound), and `core/m5n_model.hpp` (`kVocab=262144`).
- `test_audit_s5_captures.py` — Synthetic positive and negative unit test suite (writes fixtures exclusively under `s5oracle/tmp/synthetic_tests`).
- `test_audit.log` — Synthetic test run log (`Ran 9 tests in 0.053s — OK`, exit `0`).
- `audit_run.log` — Complete live audit stdout log on `/srv/dev-bulk/datasets/torchspec/nano-english/track5` (`35/35` present, exit `0`).
- `audit_report.json` — Structured JSON audit report (`schema: s5oracle_audit_v1`, zero raw token/text fields).

## What Is Verified
1. **Manifest & structural lengths/vocab**: `paired.jsonl` schema, unique capture names, allowed `split` (`train`/`eval`) and `scale` (`0`/`0.85` exact float32 bits), `1 <= rows <= 255`, arena bound `stop + tail + rows + 3 <= 1048576`, exact `VJN5CAP1` magic, header fields (`depth=3`, `dim=3072`, `top=64`, `stop`, `tail_len`, `first < 262144`, `strength_bits`), exact byte size (`40 + n * 37416`), vocab `< 262144` on `first`/`anchor`/`draft.token`/`chosen`/`top.id`, finite non-negative draft margins, finite draft hiddens, finite top-64 logits, `gated in {0, 1}`, and detection of truncated/corrupt/unexpected `.cap` files.
2. **Anchor & token alignment**: `anchor.ids` SHA-256 matches `anchors_sha256`, length matches `rows`, optional `{name}.1.ids` length/vocab checks, contiguous `pos == stop + tail_len + t`, exact `.cap` `anchor == anchor.ids`, plus diagnostic tracking of `first == anchor[0]` and `chosen[t] == anchor[t+1]` (warning on base divergence; optional `--strict-base-alignment`).
3. **34/35/2 thought gating**: Exact sequential replay of `m5n_concise::State::scan` (`inside = (tok == 34) or (prev_inside and tok != 35 and tok != 2)`), `base` always `0`, `think` active count `> 0`, elementwise equality with recorded `gated`.
4. **Top-64 teacher order and chosen**: `top_id[:, 0] == chosen`, strict descending logits with ascending token-id tie-break, zero duplicate IDs per row (including non-adjacent), finite logits, vocab bounds.
5. **Pre-EOS trimming**: Hard fail on EOS (`2`) anywhere in `anchor.ids` or `.cap` `anchor`; tracks `chosen == 2` row positions and excludes post-EOS rows from depth eligibility (`pre_eos_rows`).
6. **Depth 2/3 eligible rows**: Strict boolean `(n, 3)` eligibility requiring `t + j < n`, pre-EOS, previous depth eligible, and previous draft token matching **both** actual `anchor[t + j]` **and** teacher argmax `chosen[t + j - 1]`. Also provides `verify_depth_mask(...)` and optional `--depth-mask-dir` to audit external `*.depth_mask.npy` files.

## Verification Results

### Synthetic Tests (`test_audit.log`)
- Exit code `0`, `9/9` tests passed (`0.053s`).
- Covers: valid base+think pair with sentinel token-leak check; missing capture exit codes (`0` default / `1` with `--require-complete`); bad magic, truncation (`incomplete_or_truncated`, `ok=False`), trailing garbage (`fail`, `ok=False`); OOB vocab and NaN/Inf/negative values; `pos` gap, anchor mismatch, EOS in anchor; `34/35/2` thought-gate rules (including base nonzero gate and unclosed `35`); top-64 argmax/order/tie-break/non-adjacent duplicate errors; **bad depth masks** (depth-2 anchor-only mismatch, depth-2 teacher-only mismatch, depth-3 anchor mismatch, post-EOS depth-1/2, out-of-bounds depth-2/3, non-monotone chain, and CLI `--depth-mask-dir` reject/accept); unexpected `.cap` file and arena overflow.
- Note: the initial test run caught a bug where `has_failures` omitted `incomplete_or_truncated > 0`; fixed before re-running all tests (`9/9 OK`).

### Live Track 5 Audit (`audit_run.log`, `audit_report.json`)
All `35/35` captures arrived completely within the wait window (finished `2026-12-29T04:18:46+01:00`, ~4m27s after start; well inside the 7-minute cap).
- `COUNTS manifest=35 pass=35 fail=0 truncated=0 missing=0 unexpected=0 pairs_ok=8/8 pairs_fail=0`
- Extra check (no tokens printed): `PAIR_FIRST_EQ_CHECK pairs=8 mismatches=0`, `ZERO_HIDDEN_ROWS: []`.
- `EOS_IN_CHOSEN`: `8192-answer-code.base.cap` (`rows=45`, `first_chosen_eos_row=44`, `post_eos_chosen_rows=0`), `249984-answer-code.base.cap` (`rows=80`, `first_chosen_eos_row=79`, `post_eos_chosen_rows=0`).
- All `8/8` `think` captures have `gate_on=255` (token `34` opens at row `0`, no `35`/`2` inside the 255-row window).
- `CAPTURES_WITH_ANCHOR_TEACHER_GAP: 31/35` (expected replay divergence in `think`, and minor `1..15/254` step divergences on `base` captures flagged as warnings; `249984-answer-prose.base.cap` and `1047552-public-code.base.cap` also had `first_ok=0`). This validates why strict depth-2/3 eligibility checks both `prev_draft == prev_anchor` and `prev_draft == prev_chosen`.

#### Draft Prefix Acceptance (strict anchor + teacher + pre-EOS eligible)
| Group | Caps | Rows | d1% | elig2 | d2_cond% | elig3 | d3_cond% | meanL_h3 | rawL_h3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `eval/base` | 9 | 2295 | 79.87% | 1818 | 69.14% | 1245 | 60.00% | 1.677 | 1.678 |
| `eval/think` | 3 | 765 | 74.64% | 554 | 64.44% | 347 | 59.94% | 1.487 | 1.494 |
| `train/base` | 18 | 4205 | 58.72% | 2435 | 52.03% | 1251 | 50.12% | 1.041 | 1.042 |
| `train/think` | 5 | 1275 | 67.76% | 833 | 61.58% | 494 | 57.29% | 1.308 | 1.308 |
| `eval` (all) | 12 | 3060 | 78.56% | 2372 | 68.04% | 1592 | 59.99% | 1.629 | 1.632 |
| `train` (all) | 23 | 5480 | 60.82% | 3268 | 54.47% | 1745 | 52.15% | 1.103 | 1.104 |

#### Base vs Active (`think`) Top-1 Agreement
| Split | Pairs | Rows | top1_all% | gate_on% | draft1_agree% | base_top1_in_think_top64% | think_top1_in_base_top64% |
|---|---:|---:|---:|---:|---:|---:|---:|
| `all` | 8 | 2040 | 93.97% | 93.97% (1917/2040) | 91.23% | 100.00% | 100.00% |
| `train` | 5 | 1275 | 93.49% | 93.49% (1192/1275) | 90.27% | 100.00% | 100.00% |
| `eval` | 3 | 765 | 94.77% | 94.77% (725/765) | 92.81% | 100.00% | 100.00% |

## Independent Rerun Instructions (works even if captures are incomplete)
```bash
# Default rerun (succeeds with exit 0 if all present captures pass; reports missing captures without failing):
VJ_ALLOW_GPU=0 python3 /srv/dev-bulk/builds/m5n/fast/agents/s5oracle/audit_s5_captures.py \
  --track-dir /srv/dev-bulk/datasets/torchspec/nano-english/track5 \
  --json-out /srv/dev-bulk/builds/m5n/fast/agents/s5oracle/audit_report.json

# Require all manifest entries present and intact (exit 1 if any missing or truncated):
VJ_ALLOW_GPU=0 python3 /srv/dev-bulk/builds/m5n/fast/agents/s5oracle/audit_s5_captures.py \
  --track-dir /srv/dev-bulk/datasets/torchspec/nano-english/track5 \
  --require-complete

# Optional: also verify saved external depth masks (<capture>.depth_mask.npy or <id>.depth_mask.npy):
VJ_ALLOW_GPU=0 python3 /srv/dev-bulk/builds/m5n/fast/agents/s5oracle/audit_s5_captures.py \
  --track-dir /srv/dev-bulk/datasets/torchspec/nano-english/track5 \
  --depth-mask-dir /path/to/saved_masks

# Optional: bounded wait up to 420s if no .cap files have arrived yet:
VJ_ALLOW_GPU=0 python3 /srv/dev-bulk/builds/m5n/fast/agents/s5oracle/audit_s5_captures.py \
  --track-dir /srv/dev-bulk/datasets/torchspec/nano-english/track5 \
  --wait-sec 180 --poll-sec 15

# Re-run synthetic positive/negative unit tests:
VJ_ALLOW_GPU=0 python3 /srv/dev-bulk/builds/m5n/fast/agents/s5oracle/test_audit_s5_captures.py
```
Exit codes: `0` pass (missing allowed unless `--require-complete`), `1` audit/integrity failure or incomplete when `--require-complete`, `2` missing `--track-dir` / CLI error.
