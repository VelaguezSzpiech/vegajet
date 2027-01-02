# HY4.1 HTTP campaign

This directory contains the B03 serialized HTTP baseline, T03 tool protocol checks and T04 template cache comparisons. All three use a single engine slot and the same adapter. A simultaneous burst of eight clients is still one native generation at a time. This campaign cannot certify multi-slot inference or a coding solve rate.

## CPU-only fixture

From the repository root, run the following command using a new directory under the bulk build tree.

```bash
P=/srv/dev/projects/hy41-flash
B="$DEV_BULK/builds/hy41/cert-1229-1229"
export TMPDIR="$B/tools"
H="$B/live5-readonly/build/engines/hy41"
"$P/heavy.sh" python3 -B tools/hy41/campaign/protocol/offline.py \
    --tokenizer "$H/tokenizer.json" \
    --out "$TMPDIR/protocol-offline-01" --ctx 262144 --blocks 3
"$P/heavy.sh" python3 -B tools/hy41/campaign/check_protocol.py \
    --out "$TMPDIR/protocol-stress-01"
```

Requirements are Linux, Python 3.10 or later with Jinja2 and jsonschema 4.x, g++ with C++20 and the installed tokenizer. The test compiles a fresh Spine bridge and loads only the handler definitions. It exercises the real router CLI and HTTP handler over loopback. A Python fixture supplies scripted token, telemetry and rank records. The test never enters `live.initialize`, starts a model or requests a reservation. The fixture labels its output synthetic, suppresses throughput ratios, and checks invalid requests, swapped identities, thermal frames, corrupted IDs, changed outputs, trailing traffic and active disconnects.

## Guarded collection

The live entry point requires a reviewed, sealed diagnostic HY pack with the approved HTTP adapter, strict numeric serializer, compiled Spine bridge, committed tracing and paired watcher supervision. The parent campaign supplies the authorized SHA-256 of `live.sha256`. Do not infer this pin from a deployment. Run outside a reservation. The client delegates safety checks, TP3 approval, launch, shutdown and drain to `campaign/live.py` and `Client.opened()`. A preflight refusal is a blocker. Nothing here changes thermal limits, clears a trip or releases a hold.

`pack_identity.py` distinguishes historical archives from the eligible pair. Only the marked cancellation binary may run `cancel` or `all`. Changing a manifest, host, supervisor, text adapter, CLI or proposal arm invalidates the corresponding registration. Archive recognition permits CPU replay only. A matching digest grants no device access.

The following is a short smoke configuration for an operator who has verified the pin and safety prerequisites. The input variable `PIN` is the reviewed manifest digest. Each collection needs its own fresh output directory.

```bash
python3 -B tools/hy41/campaign/protocol/run.py --live \
    --pin "$PIN" --reset --ctx 262144 --seconds 360 --phase burst \
    --route both --widths 1 2 --blocks 1 --out "$B/protocol-smoke-01"
python3 -B tools/hy41/campaign/protocol/run.py --live \
    --pin "$PIN" --reset --ctx 262144 --seconds 1800 --trace 1 --phase stream-tools \
    --route both --out "$B/protocol-tools-01"
# Use the independently reviewed cancellation binary for this separate phase.
python3 -B tools/hy41/campaign/protocol/run.py --live \
    --pin "$CANCEL_PIN" --reset --ctx 262144 --seconds 300 --trace 1 \
    --route both --phase cancel --out "$B/protocol-cancel-01"
```

For the full width comparison use `--phase burst --widths 1 2 4 8 --blocks 3`. The `all` phase runs burst, template, both tool transports and cancel. `--blocks`, `--widths`, `--offset` and `--budget` apply to bursts and template comparisons. Tool cases use `--tool-budget` independently. Cancellation interrupts a 512-token generation immediately after the first real content delta. Its digest must match the first parser-emitted piece from the committed IDs. The cancelled native event must end before a subsequent drain request begins. `--route both` is the default. Keep the 1048576-token configuration separate from 524288 and 262144. These are server capacities. Each row records actual prompt length independently.

Use the shortest approved lease that covers measured startup, work, thermal pauses and shutdown. The shared harness allows 180 to 21600 seconds and reserves 40 seconds at the end. Three blocks across all widths and both routes schedule 360 burst requests and 406 template requests. The `tools` phase includes 44 nonstreamed generation requests and four deliberate HTTP 400 admission controls. `stream-tools` adds the same 44 cases via SSE. The cancellation phase includes two disconnects and four checks before and after the disconnects. Split by phase, route, width and block offset when necessary. Only paired blocks from the same controlled experiment may be combined. Timing with tracing enabled is diagnostic. Use independent confirmation for any speed claim.

Defaults use stock weights, no reasoning, greedy decoding, no drafts, native prefix reuse off and committed trace level 1. `--trace 2` adds per-layer diagnostics. `--overlay` and `--reset` select explicitly separate arms and require the matching pack. Neither semantic quality nor a changed weight set is counted as a lossless speedup.

## Numeric integrity and independent controls

A decimal or exponent token must retain its mathematical decimal value when serialized by the JSON publisher. The adapter checks the decimal source against the shortest round-tripping representation before schema validation. Ordinary `0.1`, `2.0`, `200e-2` and exact large integers survive. `2.0000000000000001`, `1e-400`, and `4e-324` cannot be rounded and published. Duplicate keys, overflow and nonfinite tokens also fail. An invalid second member discards the entire cluster. A retry consumes only the remaining request budget after a valid terminal stop. Explicit tool prohibition permits no retry.

Apply the same checks before re-encoding an attached-router request, after decoding the outer frame, and on the inner JSON of a function call or an SSE input delta. The Messages tests pass through the actual C++20 normalizer. A successful response must reproduce the native IDs, ordered calls and terminal reason. Tool arguments are data and are never executed.

`seal_numeric.py` and `seal_paired.py` make new private archives. The latter compares two construction orders byte for byte, including file modes. They never update the live directory. The following checks stop before live initialization. The first uses scripted IDs and the real handler and bridge. The second verifies release selection with network and process launches blocked.

```bash
C=tools/hy41/campaign
python3 -B "$C/check_numbers.py" --pin "$PIN" --out "$TMPDIR/strict-direct.json"
python3 -B "$C/check_numbers.py" --pin "$CANCEL_PIN" --out "$TMPDIR/strict-cancel.json"
python3 -B "$C/check_commands.py" --protocol-only --out "$TMPDIR/commands.json"
```

## Routing and evidence

The client invokes `vegajet-run router` with `--attach-hy41-context`, `--attach-hy41-weights`, `--attach-hy41-ready` and the existing leased localhost backend port. The router checks the launch receipt and validates the server's model, weights, exact context, single active slot, zero parked slots, age and live thermal frame before forwarding each request. The attachment path has no backend launch, switching or shutdown operation. The receipt is local evidence from the guarded collector. It is not a GPU credential. The queue and live supervisor retain authority.

B03 releases requests at one common time, using one serial caller versus one thread per request. Each paired block alternates ABA or BAB in seeded order. The primary metric is client-visible wall time. A separate streaming burst records first nonempty generated content and subsequent delta arrival times. A delta can span multiple tokens. Engine first-token time is measured inside the HTTP adapter. Caller wait, router wait, engine lock wait and total arrival-to-finish time are reported separately. T04 compares full rendering and tokenization against an authenticated warm template ticket per independent client. It also checks foreign tickets, reordered tools and changed schema. No ticket is written into evidence. The reported ratio is the mean control duration divided by the mean candidate duration within a block. Confidence intervals resample 10,000 whole blocks once at least three are available. No p95 is reported below 100 observations per group.

T03 checks direct and routed OpenAI and Messages formats, required, named and disabled tools, ordered parallel calls, nested types, Unicode and disallowed paths. Calls are parsed and scored without execution. An explicit `none` choice with retries is an admission error and must produce no native trace. A rejected generation counts as a quality failure even when HTTP framing and parser rejection agree. `exact` checks parity across counterpart requests including discarded and failed attempts. It does not imply a successful call or solve. A retry requires a malformed natural stop with remaining budget. The dedicated CPU stress test exercises invalid clusters, unnecessary retry attempts, malformed terminal framing and disconnects before publication on both APIs and both routes.

- `dispatch-*.json` records route, temperature and time before dispatch. `failed-dispatch-*.json` captures the failure phase, including post-native failures. `batch-*-wire.json` stores observed IDs, timing and input commitments before native reconciliation. `batch-*.json` adds native order, output checks and bracket membership.
- `native-commitments.json` stores complete native IDs, separated EOS, per-rank record digests and whole-event digests. Both the HTTP response and the reconstructed parser output must agree. Stream IDs come solely from committed trace rows. No generated call ID is reused.
- `protocol.json` stores paired blocks and outcomes. `latency.json` stores live timing summaries. `live.json` includes the shared final audit, source hashes and lease drain status. The audit rereads the full final log in native order, including aborted and retried requests.
- Any missing native case, extra traffic, wrong stop, incomplete stream, cache contamination, altered rank, output mismatch or thermal fault invalidates the run. Review the final status and individual outcomes. A collected diagnostic never promotes a candidate.
