# HY41 offline reading and parallel candidates

The first-pass C++20 fixtures in this directory run on CPU. The native follow-ups are in [R01 Engram I/O](engram/README.md), [R02 expert grouping](group/README.md) and [R03 terminal reader](final/README.md). Each uses a private candidate tree. None is a production switch. The initial CPU tests use seed 1229, compare finite FP32 words and fail even in release builds. Run those fixtures from a fresh bulk directory with `repo` set to the absolute checkout path.

```bash
set -eo pipefail
export TMPDIR=$PWD
src=$repo/tools/hy41/reading/test_reading.cpp
flags=(-std=c++20 -I"$repo" -pthread -Wall -Wextra -Werror -pedantic -ffp-contract=off)
g++ "${flags[@]}" -O2 "$src" -o reading
./reading --million | tee million.log
g++ "${flags[@]}" -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie "$src" -o reading-san
./reading-san | tee san.log
```

`--million` changes R04 from 4097 to 1048576 synthetic input IDs. This consumes more PRNG draws, so later fixtures differ. All A/B arms within a test use identical inputs. Exact float checks compare finite FP32 bit patterns, not tolerances. ID streams are compared per request, not in batch order. Timing is single-run elapsed CPU host time including allocation, not a throughput estimate.

| ID | Control → opt-in | What is and is not proved |
|---|---|---|
| R01 | `engram` direct → `Fetch::grouped` → `Fetch::pipeline` | Sort physical offsets within a batch, gather each distinct packed row once, scatter and accumulate in original order. Next batch is copied asynchronously while current rows are decoded. At most two stages of 1–512 rows each, 864 packed bytes per row plus indices. Tests include straddling rows, duplicates, partial final batch and bad IDs. In-memory synthetic IQ4_NL, not file faults, Engram hashing, convolution or storage overlap. |
| R02 | `moe` → grouped over 256 prompt steps | FP32 gate/up, clamped SwiGLU, down, weighted reduction. Up to 512 rows × 16 routes. Budget checks only staged vector bytes, not job metadata. Tied-weight lists are inputs in supplied order; no router or packed expert decoder. |
| R03 (X) | `Reader::run` separate final step → `include_last` | Compare first logits and 64 greedy IDs around tile boundaries, 2633 and 3497. Same per-row arithmetic in both paths. Does not resolve engine drift or test different kernel reductions. |
| R04 | uninterrupted → quantum 128/256/512 | Fixed 128-row K/V projection tiles with causal 512-row ring. Interleave a separate pending 64-token decode; compare first logits, main and peer IDs. Gap measured in prefill rows while pending, not latency. No real concurrent execution. |
| R05 (X) | independent → nonzero `split_prefix` | One load per common leading KV row, separate per-query state and tail, stable max/rescaled mass merge. Empty selection returns zero. Require finite outputs and absolute error below 1e-5 on these bounded fixtures only. **Not exact:** mixed partitions changed bits. No production attention sink, mask generation or index selection. |
| R06 | independent → `coalesce` | Hash physical IDs in one immutable, already authorized snapshot. Keep duplicates in each reduction. Up to 32 queries × 2048 selected rows. Compare 0/50/95/100% overlap. Reduced reads do not imply faster execution; hash overhead exceeded savings here. Never use slot-relative offsets as identity. |
| P06 | `serial` → `Dispatcher::run(..., true)` | Batch output projection by surviving lane, preserving sequential predecessor, rank-ordered 128-wide corrections, confidence product and tie rules. Compare every computed logit, confidence, accepted ID and stop depth. Synthetic hidden rows and weights, not a full draft network or verification engine. |
| P07 | transient dispatcher → `replay` | CPU wave programs keyed by active count, proposal width and batching; remap compact slots each call. Check masks, changed bonus, generation and address mismatches. Program bytes exclude map nodes. Caller owns immutable inputs and authoritative live bindings through synchronous completion; no device graphs, asynchronous fences or lifetime proof. |
| P08 | `allocate` equal / raw → `Policy::adaptive` | Reserve one row per slot, greedily add only rate-improving rows using cumulative survival and marginal ms. Up to 8 slots, 8 rows each, 32 total. Compare causal target commits at budgets 4/8/16/32 with scripted proposals. Predictions supplied, not learned; no optimality, oscillation or speed claim. |
| P09 | `choose` FIFO → optional age threshold | Compare real token prefixes within tenant, restore fixture ring cuts and compare logits and continuations against cold reads. Report wait in dispatch ticks under repeated arrivals. Oldest overdue wins; threshold is not a hard deadline under backlog. Static resident prefix, no authentication or eviction system. |
| P10 | `moe` → grouped over 8 slots | Same arithmetic as R02, disjoint and correlated top-16 routes across slots. Logical tile bytes only, not hardware traffic. |

All dense hidden and vocabulary dimensions here are 8, except the specified Engram and correction dimensions. The reader is one causal attention layer. These reduced computations exercise dataflow and order, not model quality, full-context memory capacity, pinned checkpoint parity, TP communication, accelerator performance or production safety. No exact-path promotion follows from this suite.
