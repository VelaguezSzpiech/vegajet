# Verified prefill cancellation

The older raw5 server could end the transport without emitting a native committed-trace END when interrupted during prefill. The dedicated raw7 host closes the trace, records the last safe boundary and clears partial request state. Existing pack files and the normal completion parser remain unchanged.

## Evidence contract

A genuine prefill cancellation requires BEGIN, an explicit PREFILL_CANCEL and END with count zero, reason cancelled and no draft offers or accepted drafts. The reader path records a completed batch boundary before the end of the prompt. Grouped prefill records its four-row boundary. Far recomputation at prompt length minus one includes the actual preceding READER evidence. The 512-token, 128-row, @k4 profile also checks cache eligibility, reuse and progress. At a full prompt boundary the ordinary path must finish or select the far recompute case.

A positive-commit cancellation requires at least one absolute, contiguous committed row and fewer commits than the requested budget. One committed row cannot have a draft offer on this arm. The offline fixture switch permits an unmarked zero only for an explicitly synthetic failed transport. It is disabled by default and absent from the acquisition route. Cancellation records cannot certify completed continuations. A repeat with identical input, a genuine cache miss and an uncancelled reference is needed to check recovery.

`strict.py` supplies the generic grammar. `cancel_profile.py` applies the current profile after parsing. The task collector uses its own stricter miss-only policy with the same boundary rules. Raw5 historical captures with incomplete prefill traffic remain failed evidence. Never infer a marker the host did not produce.

## Reproduced artifacts

All paths below start at `$DEV_BULK/builds/hy41/cert-1229-1229/raw/boot1511`.

| Component | Evidence |
|---|---|
| Host | `r7-cancel-{a,b}/composition.json` with SHA-256 `3a97076bda2e09e5084ac3e74cc146e9038b8f4972a2a7a5c8af5a5362aba046` for the executable |
| Timed runtime | `b066ea2681bea92a9422790294bdc3cc8cbce632253101a7e4ce57b8010633b8` |
| Timed package | `channels2-a/cancel` and `channels2-b/cancel`, both `e2b64913521430f286501386b6aa31747745b330ab6db526705e2e84219bfd74` |
| CPU receipts | `cancel7-proof2.log`, `proof.48zH0aVb/native.log`, `proof.48zH0aVb/recompute.log` and `proof.48zH0aVb/output.sha256`. Real C++ pipe receipts for grouped, reader and far recompute cases. Host object, reverse patch comparison and 81 negative controls passed. |
| Independent review | `audit-cancel-v1.log` passed the offline audit with three P2 findings. Subsequent tests cover impossible offers, grouped progress and the far recomputation branch directly. |
| Alternate G restore | `g-cancel-proof1.log` and `g-cancel.gyxjd1Dv`. CPU restore interruption and clean retry for Q5 and Q8 pages. Separate older G5 source and parser. |

The G5 restore interruption happens before the usual BEGIN. Its isolated parser distinguishes a partial restore with no reusable prefix from a complete restore using the actual hit source and row count. The current G timed checkpoint pack and the raw7 cancellation pack are separate experiments. No combined G7 cancellation result exists.

## Offline controls

Run from the isolated checkout with the campaign environment and a private bulk temporary directory. These read existing CPU receipts and a historical completed trace.

```bash
B="$DEV_BULK/builds/hy41/cert-1229-1229"
Z="$B/raw/boot1511"
T=tools/hy41/determinism/cancel
C="$Z/proof.48zH0aVb"
python3 -B "$T/test_strict.py" "$C/native.log" "$B/r2633b/server.log"
python3 -B "$T/test_profile.py" "$C/native.log" "$C/recompute.log" "$B/r2633b/server.log"
```

The full proof assembles a private copy under a fresh directory, compiles the modified host object, runs the pipe controls, reverses both patches and compares the originals. The timed launch supervisor is applied separately by the campaign sealer. Rollback uses the untouched baseline. No GPU, network listener or package activation is involved in this proof. Real cancellation timing, disconnect transport, final drain, subsequent target parity and memory safety still require approved measured runs.
