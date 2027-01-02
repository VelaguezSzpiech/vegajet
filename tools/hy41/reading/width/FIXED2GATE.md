# D04 fixed2gate pre-registration

Prepared before implementing the one-slot control. No hardware run is authorized by this document.

## Hypothesis and paired comparison

Compare fixed2gate against fixed2 at identical model files, prompt IDs, draft profile, context, copy route, token budget, thermal envelope and serving order. The incumbent comparison is adaptive4 with cumulative FP32 confidence 0.80 and the existing 500-pass forced refresh. Also keep cap2 with the same cumulative confidence to separate the width cap from the change in decision rule. Use DFly only first to isolate the one-slot change, then pair results on the stock and D01 copy paths. Raw, copy hits, unavailable drafter, region boundary, context tail, EOS, cancellation and reset remain native.

The active Q8 layout has three slots. With ordinary fixed2 the host uses the native forced-refresh threshold of zero, computes all three and verifies at most the anchor and slot zero. The new diagnostic uses the existing gated head with a private device stop threshold of 2.0. The sigmoid confidence is in [0,1], so its first comparison always stops after slot zero. This also covers a confidence rounding to exactly one. As in fixed2 the host accepts slot zero for verification regardless of its confidence. Only a token equal to the exact target argmax can extend the commit. Slots one and two must contain the native skipped marker and zero confidence on all three ranks. Host and device use the same threshold for the native skipped-slot integrity check. Do not feed skipped IDs to verification. Invalid confidence, slot counts, tokens, markers or rank disagreements must fail closed.

The gate removes **two of three computed slots per eligible DFly round**. It does not remove two thirds of the draft wall time. The launch list, hidden-state preparation, embeddings, slot zero, stop checks and result copies remain. Copy hits and raw overrides have zero expected savings. Fixed2 and fixed2gate should have exactly the same per-position decisions, slot-zero IDs and confidence bits, target row histogram, committed IDs, trace hashes and result bytes. Any reported speedup must come from measured elapsed time with equal outputs. The 15.028 ms historical mean verify bucket is unchanged by construction for that paired comparison. A reduced mean relative to adaptive4 can still lose on commits per round.

## Pre-implementation predictions

From the pinned short English historical traces in width-history-v1.json, using contiguous spans, no copy and no cross-gap credit, the fixed2 control gives the following expectations. These are replay counts. A wasted verification row is a target row evaluated but not committed after a miss.

| Trace | Commits | Rounds | Eligible DFly | Slots before | Slots after | Target rows | Wasted rows | Remaining µs/round to match historical raw at 980K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Code | 294 | 162 | 162 | 486 | 162 | 324 | 30 | 3393 |
| Tool | 203 | 111 | 108 | 324 | 108 | 219 | 16 | 3676 |
| English | 294 | 173 | 173 | 519 | 173 | 346 | 52 | 2192 |

The corresponding 980K verification-only projections are 8534, 8393 and 9113 µs per committed token. Each already exceeds the 7692 µs/token total budget for 130 tok/s. Improvement over fixed2 alone is insufficient to displace the incumbent.

## Acceptance and rejection

1. On CPU compare every fixed2 decision with fixed2gate using the pinned fixture including the final one-row tool spans. Execute the actual HIP stop and idle bodies under CPU emulation. Test saturated logits, zero, threshold edges, stale buffers, invalid IDs and skipped-marker corruption. Verify the resulting host builds reproducibly.
2. On eligible supervised hardware, alternate orders and include both thermal and host work in per-request elapsed time. Record commits divided by wall time, pass time by actual target width, computed slot histogram, offered/taken counts, wasted rows, cleanup and task success. Check first ID/hash disagreement, role boundaries and exact tool payloads. Retain all failed attempts.
3. Reject on any output, raw override, launch proof, confidence, skipped slot, thermal, resource, timing or rollback violation. Preserve the incumbent until measurements beat adaptive4 as well as fixed2 on the intended workloads without worsening verified coding task completion. No dispatch registration follows from this pre-registration.
