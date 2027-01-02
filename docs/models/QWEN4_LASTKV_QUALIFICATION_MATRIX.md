# Local LastKV swarm qualification (not yet run on MI50)

The `tools/q4/lastkv/qualify.py` client is a **supplement** to the existing
`tools/q4/live/live_test.py`, `tools/qwen4exp_parity.py` and real OMP workload,
not a replacement for them. It requires explicitly started servers on
loopback; it will never launch or claim an exclusive GPU lease. Use the existing
rig guards and lease, and unload one arm before starting the next. Do not start
until the experimental LastKV serving path really exists and the adapted pack,
code objects, and allocator have independently passed their prerequisites.

## Plan, then qualify in order

1. Run `python3 tools/q4/lastkv_capacity.py --slots 16 --ctx 128000 250000 500000`
   with the real adapted weights plan and per-rank extra allocations when
   available. This is projection, not evidence that the hardware fits. Read
   `QWEN4_LONG_QSA.md`, Iron Rule baseline docs and previous pass/fail evidence.
2. Launch the **existing stock** Qwen4 TP3 server for a 16-chat/118K baseline;
   measure it under the same power/thermal policy, generation settings and
   representative fixture/task family as the candidate. Keep exact source,
   pack, drafter, launch metadata and capture. The user-reported ~60 tok/s/chat
   is the desired speed, not an automatically accepted baseline. Do not label
   a one-card baseline as TP3. Main's launcher now supports 262144 tokens.
   Before claiming comparative improvement, run stock at **16×250000** too,
   with the *identical fixture SHA / client IDs / output budget* and the same
   stock artifact as 118K. Pass its capture and telemetry as `--stock-250k
   STOCK_CAPTURE STOCK_TELEMETRY`. The output gives signed peak-GiB savings per
   rank and minimum-chat speed difference. If stock cannot fit, preserve the
   actual allocation failure; a missing control returns null, never a speedup.
3. Launch **adapted LastKV** Qwen4 independently with the explicit experimental
   ABI and the actual adapted checkpoint/adapter identity. Do not use the stock
   weights, raise the launcher cap blindly, or claim a selector-only build is a
   LastKV implementation. Qualify 16 chats with 128K, then 250K, then 500K; stop
   at the first failed stage, capture why, and fix offline. Test raw and MTP
   behavior, cold prefill, cached continuation/rollback, near-window boundary,
   retrieval, tool JSON and representative real OMP tasks. Retain the same
   candidate source/weight/drafter/quant/launch identity for each stage except
   context allocation. No routed experts or mutable KV in DDR4; static PLE
   lookup backing is allowed, but do not use parking/prefix sharing to hide
   a slot footprint in this qualification.
4. Capture actual per-rank peak allocated memory across prefill and decode,
   observed simultaneous active slots, allocator/pool mutable-KV-host and
   routed-expert-host allocations, parking and guard state. AMD total VRAM
   counters alone or host RSS are **not** proof of no expert/KV spill. Use
   actual allocator instrumentation; if unavailable record this as pending
   and don't fabricate zero values. Record all 3 ranks independently, never
   merely aggregate. Capture every run's identity and telemetry provenance.
5. Independently validate the **adapted** checkpoint against a reference, not
   exact stock-Qwen tokens. Retain at least 630/640 matching reference tokens
   and mean KL < 0.002 as the proposed repo quality gate, plus the real OMP,
   tool JSON, recall and cache rollback checks. Reference should be actual
   LastKV semantics and same adapted weights; vendor claims do not qualify.

## Client probe and evidence gate

Prepare a local JSON fixture of exactly 16 unique `id` entries, each with a
`messages` OpenAI chat list and `expected_substring` planted marker. Optional
`tools` are forwarded. Use representative, independently sized prompts with
markers and ask for enough output to exercise sustained decode (≥64 actual
completion tokens). Pre-size using the actual tokenizer; each stage must
observe prompt usage within 512 tokens of its context budget minus the
requested output limit. A synthetic marker test does not alone establish real
agent quality. Use a distinct fixture per context and use equivalent content
and difficulty for the baseline/candidate comparison.

Run the client only after explicitly starting a local server with the proper
lease. Example (replace shell variables with real values):

```bash
# Artifact hash is a SHA-256 of a stable manifest binding source/pack/adapter/
# quant/draft/build/settings, excluding context, so stages compare same bits.
# Give each executed arm/stage a unique run id; preserve sanitized artifacts.
FIXTURE_SHA=$(sha256sum "$FIXTURE" | cut -d' ' -f1)
python3 tools/q4/lastkv/qualify.py capture --url http://127.0.0.1:8090 \
  --model "$MODEL_ID" --context 118000 --max-tokens 128 \
  --artifact-sha256 "$STOCK_ARTIFACT" --fixture "$FIXTURE" \
  --fixture-sha256 "$FIXTURE_SHA" --run-id "$BASE_RUN" --out stock.capture.json
# Repeat capture with the adapted server and distinct 128000, 250000, 500000
# contexts, unique run ids, properly-sized fixtures and the same adapted artifact.
python3 tools/q4/lastkv/qualify.py gate \
  --baseline-capture stock.capture.json --baseline-telemetry stock.telemetry.json \
  --candidate 128k.capture.json 128k.telemetry.json --through 128000
# Only after earlier stages pass (then progressively append stage pairs):
python3 tools/q4/lastkv/qualify.py gate \
  --baseline-capture stock.capture.json --baseline-telemetry stock.telemetry.json \
  --candidate 128k.capture.json 128k.telemetry.json \
  --candidate 250k.capture.json 250k.telemetry.json \
  --candidate 500k.capture.json 500k.telemetry.json --through 500000
```

The default gate is 60 client-observed delivered completion tokens/sec **per
chat** at every candidate stage; report any different threshold explicitly.
Client SSE timing is not kernel-only timing. Capture stores only timings,
usage, pass flags and a generated-text SHA, not full prompts/answers. It checks
16 overlapping requests and simultaneous decode intervals (not only queued HTTP requests);
actual simultaneous active slots require instrumented telemetry. An API error or missing usage fails, rather than fabricating tokens.

For each capture supply an independently recorded local telemetry JSON object
with these fields. This is a schema template; values written as `<...>` below
must be replaced with actual measured numbers/strings/booleans, not estimates.
Do not treat this example or a CPU synthetic fixture as rig evidence.

```text
schema: 1
kind: operator_measured_mi50
run_id: <same unique run id as capture>
artifact_sha256: <same stable manifest SHA-256 as capture>
fixture_sha256: <same fixture SHA-256 as capture>
context: <118000 | 128000 | 250000 | 500000>
slots: 16
tp: <observed actual TP count, must be 3>
device: <observed gfx906>
active_slots_peak: <observed simultaneous active slots>
evidence_ref: <sanitized telemetry artifact/commit reference>
telemetry_covers_entire_run: <verified boolean>
mutable_kv_host_bytes: <maximum actual, including reserved pool allocation>
routed_expert_host_bytes: <maximum actual, excluding static PLE>
parked_slots_peak: <actual>
rank_peak_bytes: [<rank0>, <rank1>, <rank2>]
quality:
  omp_behavior_pass: <real task verification boolean>
  tool_json_pass: <real result boolean>
  cache_rollback_pass: <real result boolean>
  evidence_ref: <sanitized quality artifact reference>
  reference: <lastkv_adapted_checkpoint, candidate only>
  ref_tokens: <640, candidate only>
  same_tokens: <actual number, candidate only>
  mean_kl: <actual numeric, candidate only>
```

The evidence gate validates provided records; it cannot attest that an operator
measurement is true. Existing source lacks a single verified allocator-spill
telemetry exporter suitable for proving these fields across all LastKV stages;
that remains an integration/qualification requirement, not a reason to assume
zero. On any failure preserve the run and record a win/failure/handoff via the
repo's structured public-safe evidence protocol, if present, or the existing
qualification evidence convention. Keep raw/local logs private. Do not promote
on an Iron Rule projection alone.
