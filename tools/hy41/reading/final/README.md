# R03 terminal prompt reader

The direct substitution failed the exactness criterion on nine archived raw cases at 2633, 3497 and 8192 tokens. The winning token and rank-local winning IDs agreed in all nine cases. Each of the 27 recorded FP32 rank values differed. The archived runs predate the current thermal observer. They support rejecting this mathematical substitution, with no new hardware measurement.

## Private candidate

The separate candidate keeps the ordinary one-row target recomputation. It removes dead work in the final prompt batch only after layer 41's persistent outputs and ordered selection. The original final-batch plan is built, checked for bounds and joined expert strides, and truncated at an audited boundary on each rank. Substituting a non-final batch would change the KV GEMM. The caller treats the sentinel as a mandatory recomputation, skips unnecessary hidden-row download and upload, and emits a CUT receipt. A cancellation or a stock-only fallback keeps its own path.

Only a fresh stock prompt longer than 2048 tokens with no hits, prefix RAM, overlay or drafts can take this path. It requires way 31, 128 rows, detail trace 2, corrected padding and active generation. The original launch guards, loader and tuned kernels are retained.

All evidence paths below start at `$DEV_BULK/builds/hy41/cert-1229-1229/raw/boot1511`.

| Evidence | Scope |
|---|---|
| `r03-fast-v3/plans.log`, `r03-san-v3/plans.log` | 924 CPU plans at 262144, 524288 and 1048576 contexts. Fast and ASan/UBSan logs both have digest `4de4d6933195b47262a7c8fd8f819d72f120bdf93c6226616cffe2b05d1b7461`. |
| `R03-plans-verify-v3.log` | 4,983,900 retained launches, 623,434,944 bytes of arguments checked, 98,880 omitted launches and 263,364 persistent writes. The 471 negative controls include three altered cross-rank boundaries per context. |
| `r7-r03-{a,b}/composition.json` | Same C++20 private host `fb5b4b84c0d8d75891d62176b34fd242ec04aec90fcb60c6c86e27b8970d2288` with separate sealed mode markers. |
| `channels2-{a,b}/proof.json` | Timed launch receipts for both arms. Historical channels1 and legacy packs are retained for offline controls only. |
| `R03-host-tests-v13.log` | 19 host controls and 3 synthetic archive groups, including recomputed hashes on deliberately altered evidence. |
| `audit-r7-channel-v3.log` | Independent PASS for offline eligibility with zero P0/P1. The two P2 findings led to frozen plan/boot reconciliation and heartbeat publication checks on each turn. |

## Offline replay

The paired 6n references are `channels5-a/control` and `channels5-a/cut`. Control has digest `df002d0dc3941ea39abc3a6227d24026afe67d0fd94845ea63b1ddfab524cb47`. Cut has digest `f9389bfd477bf32a3b698406f8c9ebb847d7d0ab3a80d9fab7ed81ddbe35617e`. Both archives are immutable. Acquisition requires separate private `stage-control` and `stage-cut` copies with 0700 root permissions so the campaign can write the job-specific shutdown marker. The original, timed, split and 6m guards are retired. Do not reuse receipts across collector, server or supervisor revisions.

The verifier accepts a single externally pinned acquisition and returns `OBSERVATION_ONLY`. It reconstructs the native case output and the release `BITS` digest from little-endian pairs of FP32 score bits and rank-local winning IDs. A 2048-token prompt commits the reader's first prediction directly, leaving eleven verifier rows for a 12-token request. A longer prompt recomputes all twelve rows. Scheduled execution of the shortened terminal reader still requires the separate `HY41R03 CUT` marker, exact omitted counts, and all 252 tiles and six ordered selections. The verifier rejects cross-arm intervals that begin before the prior job's final publication.

The archive comparison accepts separate, alternating jobs with one boot, distinct lease IDs and no overlapping hardware intervals. The preferred drift control is A/B/A. Save the SHA-256 of each completed live.json independently at acquisition and preserve that record outside its run directory. Recomputing a new receipt from a modified directory defeats the external provenance check.

```bash
PROJECT=/srv/dev/projects/hy41-flash
export TMPDIR="$DEV_BULK/builds/hy41/cert-1229-1229/raw/boot1511"
"$PROJECT/light.sh" python3 -B test_r03.py
"$PROJECT/light.sh" python3 -B test_archive.py -v
"$PROJECT/light.sh" python3 -B compare_runs.py --run "$CONTROL_1" "$CONTROL_SHA_1"
"$PROJECT/light.sh" python3 -B compare_runs.py \
  --run "$CONTROL_1" "$CONTROL_SHA_1" --run "$CUT_1" "$CUT_SHA_1" \
  --run "$CONTROL_2" "$CONTROL_SHA_2"
```

The acquisition entry point is `collect.py` under the campaign supervisor. It accepts a named arm and the corresponding pin, a fresh output directory, explicit native context, phase, seconds, reset and trace 2. A phase with one observation cannot certify repeatability. The near/far boundary, draft fallback, predecessor history, long stripes, reserve and last-token behavior require their own acquisitions. No package is activated by these instructions.

`EXACT_DIAGNOSTIC` covers the observed commits, ranks, selections, tiles and returned payloads in the selected phase. It does not cover every logit, a complete KV image, long unseen continuations, task quality, hardware stability or throughput. These remain unmeasured on the timed candidate. Rollback uses the untouched baseline package. Never reuse the cut package with a changed mode file.
