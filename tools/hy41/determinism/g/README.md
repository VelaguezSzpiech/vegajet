# C01 paired-reader checkpoints

The optional G integration targets the stock HY4.1 engine with a corrected packed tail, 128-row prompt reader, and a single owner of the native serve loop. It retains the deployment's original kernel objects. Sessions are serialized. Eight cache entries bound the RAM store and do not provide eight active generation slots.

The prototype source is pinned by **source.sha256** at c8cbdc23. **native.py** imports its document planner, session store and the multi directive into a fresh thermal90 extraction after the committed-row and thermal patches. It never replaces the pinned guard with the older prototype guard. The assembly logs include digests of the copied components. **stage5.py** pins the hardened frame reader, matching owner-only frame writer, sensor bridge, protocol bridge, runtime manifest, G source manifest and host executable before writing a separate package. **stage.py** preserves the earlier assembly recipe and supplies the same adapter generator. The private RAM store starts disabled. The adapter explicitly activates it with --session-mib and --session-slots and a newly generated runtime identity. Its native --g-ram option accepts no disk path or key.

## Correctness conditions

* Every G request begins with an empty legacy live/snapshot prefix. Restore matches an exact, proper prefix, checks the entire checkpoint digest and stream geometry before presenting any page, and rejects an incomplete transfer. An absent, edited or evicted prefix triggers a fresh read. Private sessions and optional group capabilities use separate namespaces. Group import and export are both bounded by the independently rendered leading system and tools IDs. This protocol assumes a trusted loopback service.
* The selected checkpoint cut is at least 512 rows, a multiple of 128, and strictly before the prompt end. A checkpoint is saved after all three status checks and before the next tile mutates the window or raw ring. Possible cut positions are the shared system/tools prefix, the last full pair before the final prompt token, and an optional caller-provided anchor.
* The image includes the complete window and raw rings, 2048 initialized near positions per sparse layer, packed far records, and completed keys and screens with their rank ownership. Byte-identical rank pages are stored once. The existing checked session uploads and downloads retain bind, bounds, thermal and cancellation checks.
* Even on a one-token suffix, G rebuilds the tail through the same reader as the control. This preserves prompt arithmetic and recreates the final hidden state and selected taps. Beyond 2048 the original target recomputes the last prompt position. No generated row, stale tap or speculative proposal enters the store.
* The original plan in slots/native_state.hpp serialized 515 sparse tiles per layer. Its three extra draft scratch tiles added 165888 bytes per card. At cut 512, the G plan covered 65101824 bytes while the old native walker covered 65267712. The corrected walker retains all initialized near positions and skips the temporary tiles. All 75 tested rank/context/cut combinations now have equal normalized DMA coverage through cut 1048448.

## Host checks

**replay.py** and **replay.cpp** use the real G policy, renderer, GEN parser, RAM codec and original A/B coding inputs. They require the same rendered bytes and token IDs in the current adapter. The private transcripts move through an anonymous pipe. Only lengths, cut names and accounting are exported. The payload oracle varies every block by prefix and address. Raw and screen contents deliberately differ between ranks to exercise non-coalesced pages.

Across Q8 at 262144 and Q5 at 1048576, the tests exercise original order, swapped serial branch order and reversed history. They check the original nine cases on each of the six passes, plus clean-cache and unrelated-scope forced misses. The run compared 8502976512 synthetic restored bytes. The forward seven turns reuse 9984 positions in total. The identical A2 prompt in a new private namespace with the common group sees 1024 shared rows. The isolated namespace sees none. **test_bridge.cpp** independently invokes the newly assembled parser and bridge, including aborted publication, cancelled uploads, failure after a partial upload, and replay after abortion.

These are CPU checks of control flow, payload integrity and layout. The synthetic state contains no measured model values. Only traces from approved device runs can establish model parity.

## Reproducible private build

Start in this folder. Set PROJECT to the historical campaign repository, NATIVE to its authenticated thermal90 extraction, BASE to the matched raw5 diagnostic runtime folder, and OBS to a fresh directory under the HY41 bulk build root. Choose unused host and home paths.

~~~bash
HY41_PROOF_ROOT="$OBS" "$PROJECT/heavy.sh" bash prove.sh "$PROJECT"
HOST="$OBS/g-host"
HOME_G="$OBS/g-home"
"$PROJECT/heavy.sh" bash build.sh "$NATIVE" "$PROJECT" "$HOST"
"$PROJECT/heavy.sh" bash check_bridge.sh "$HOST" "$PROJECT"
TMPDIR="$OBS" "$PROJECT/light.sh" python3 -B stage5.py "$PROJECT" "$BASE" "$HOST" "$HOME_G"
BUILD="$HOME_G/build/engines/hy41"
TMPDIR="$OBS" "$PROJECT/light.sh" python3 -B test_stage5.py "$BUILD"
TMPDIR="$OBS" "$PROJECT/light.sh" python3 -B test_adapter.py "$PROJECT" "$BUILD"
TMPDIR="$OBS" "$PROJECT/light.sh" python3 -B test_driver.py "$PROJECT" "$BUILD"
TMPDIR="$OBS" "$PROJECT/light.sh" python3 -B test_audit.py "$PROJECT" "$BUILD"
~~~

The host programs in this procedure are CPU fixtures. The recipe compiles the service binary without starting it. The adapter test uses the real staged request handler with the protocol endpoints replaced. The driver test supplies a synthetic Client object, including deliberate identity, cut, provenance and logit corruption.

The default package retains the exact raw5 Messages adapter and C++20 normalizer. A separate control can be assembled at another output path with **--openai-only**. The control explicitly refuses the missing Messages bridge with HTTP 503. Both builds use the same host, OpenAI adapter, guard, kernels and tokenizer. The Messages extension supports a private checkpoint via prefix_cache and cache_session. Group and anchor directives are available through the OpenAI adapter. **test_stage5.py** directly invokes the staged handler with synthetic committed IDs. It checks matching prompt IDs, output IDs, parallel tools and argument bytes, Messages SSE and rejection of malformed calls or unaligned restores. Its local socket pair has no listener.

The scope gate requires a separate private, read-only copy of the complete bridge package. A raw runtime alone cannot bind the launcher, model or collector to that package. The following G5 recipe is a historical CPU control. Its package cannot pass the current acquisition gate.

~~~bash
TMPDIR="$OBS" "$PROJECT/light.sh" python3 -B ../../campaign/seal.py pack "$ASSETS" "$BUILD" "$OBS/g5-sealed"
mkdir -m 700 "$OBS/g5-readonly"
cp -a --reflink=auto "$OBS/g5-sealed/." "$OBS/g5-readonly/"
(cd "$OBS/g5-readonly" && sha256sum --quiet -c live.sha256 && chmod -R a-w .)
ARCHIVE="$OBS/g5-readonly/build/engines/hy41"
TMPDIR="$OBS" "$PROJECT/light.sh" python3 -B test_gate.py "$PROJECT" "$ARCHIVE"
~~~

## Sealed runs and reconciliation

The campaign live client owns admission, startup, cooling, stop checks and shutdown. **driver.run_turns** consumes only that already opened client. The sealed launcher must select G, stock, committed detail 2, corrected padding, 768 MiB total RAM with eight LRU entries and the chosen native context. Raw greedy is the control. The optional draft setting is evaluated separately. The nine-turn sequence is A0, B0, A1, B1, A2, rewind, edit, branch and isolated.

| Section | Requests | Intended evidence |
|---|---:|---|
| probe | 4 | A0/B0 with cache off then G, including one shared hit |
| off | 9 | Raw no-reuse reference for each turn |
| multi | 9 | Intended warm, rewind, edit, group and isolated restores |
| forced | 9 | Fresh private capability on every request, no group |
| paired | 18 | All off followed by all G |
| all | 27 | Paired plus all forced misses |

The driver records the observed per-rank commits, absolute positions, token and stop evidence, usage, canonical tool-call digests, snapshot cut, transfer bytes, resident payload and entry count. It reconstructs the returned text and tool call arguments from the native IDs through the pinned parser. Each multi-token request binds the native proposal receipts, including the zero-draft counters in the control. LOAD must precede the matching request and SAVE must occur during its prefill. The driver replays private and group prefix lookup, MRU updates and eviction. For these fully mirrored inputs, a persisted page contributes its mask and either one shared frame or three rank-local frames. The feasibility check evaluates all such page counts. It cannot infer an individual page's contents from an aggregate byte count.

~~~bash
"$PROJECT/light.sh" python3 -B audit.py "$PROJECT" "$BUILD" "$OBS/completed-job"
~~~

Use multiple job directories for cross-process comparisons with the same build. The audit reconstructs legacy hashes with the correct denominator for direct near-reader and far-recomputed commits. Replica checks are valid here because these nine prompts are fully mirrored. The scoped session cache never changes the native allocation or attention format. Roll back by selecting the baseline package and discarding the private process.


## Mandatory scope checks for a paired G claim

The only eligible profile here is the raw7 timed launch with a private read-only archive from channels2-a or its independently reproduced twin in channels2-b. The retained archive digest must match the launch. The following commands run inside tools/hy41/determinism/g with PROJECT pointing at the campaign project and OBS at a private build directory.

~~~bash
ROOT="$DEV_BULK/builds/hy41/cert-1229-1229/raw/boot1511"
ARCHIVE="$ROOT/channels2-a/g/build/engines/hy41"
PIN=2c0f432738bed8d9415277d2cc9ffb945bd8eae28fc2ab7f978237e4802d82cf
TMPDIR="$OBS" "$PROJECT/light.sh" python3 -B test_gate.py "$PROJECT" "$ARCHIVE"
~~~

The exploratory audit can report matching repeated inputs in a single mode. Use **gate.py** for a scoped result. Its default profile is 262144 stock raw with corrected padding and committed detail 2. Supply the expected sealed package digest independently. The offline gate checks the saved prequeue decision, job ledger and drain, hardware and RAS samples, source and file hashes, full profile, tag order, exact hit schedule, uncached comparisons, legacy rank hashes, replica state and wire evidence. A forward full run requires 27 records, 21 comparisons to the first identical-input control and 11008 restored rows. Six distinct prompts occur among the nine tags. The first seven historical tags account for 9984 of the restored rows.

~~~bash
TMPDIR="$OBS" "$PROJECT/light.sh" python3 -B gate.py --pin "$PIN" --scope probe --receipt "$PROBE_SHA" "$PROJECT" "$ARCHIVE" "$PROBE_JOB"
TMPDIR="$OBS" "$PROJECT/light.sh" python3 -B gate.py --pin "$PIN" --scope sequence --receipt "$PROBE_SHA" --receipt "$FULL_SHA" "$PROJECT" "$ARCHIVE" "$PROBE_JOB" "$FULL_JOB"
TMPDIR="$OBS" "$PROJECT/light.sh" python3 -B gate.py --pin "$PIN" --scope both-orders --receipt "$PROBE_SHA" --receipt "$FULL_SHA" --receipt "$REVERSE_SHA" "$PROJECT" "$ARCHIVE" "$PROBE_JOB" "$FULL_JOB" "$REVERSE_JOB"
~~~

Each receipt is the independently retained SHA-256 of that completed job's live.json. Use the record held outside the job directory at acquisition. A newly computed hash of an untrusted archive cannot establish its origin. Cross-job checks require distinct leases, a common boot identifier, and increasing non-overlapping hardware intervals. The public gate command rejects synthetic inputs. Only the CPU test API accepts an explicitly marked fixture and labels the result SYNTHETIC_MATCH.

The raw7 G host digest is e9430f7f760ddb4ed291ca742ebb87fc7ad431b3c4c29c64963f8b683c1907c8. Its timed runtime digest is fa815d44f783d080e3b26dfeb602de12a056e3811473359dcf9496b7e2b741bd. Both copies have the same receipt in channels2-a/proof.json and channels2-b/proof.json. Earlier raw5 and channels1 packages remain offline controls. The timed launch binds the committed admission heartbeat and the child launch interval before READY. The gate checks the submission time against the saved prequeue frame, validates the health observation and model limit, and reconciles final publication time with the ledger. An uncertain publication order invalidates that sample.

The timed CPU evidence is in g7-suite-timed-v2.log. The fixture accepted 58 synthetic requests over three sequential jobs, with 52 cross-job comparisons. It rejected overlapping intervals, a repeated job ID and three isolated synthetic/production classification conflicts. No throughput follows from that fixture. The independent audit in audit-r7-channel-v3.log passed the offline eligibility checks. Its two lower-severity findings led to per-turn publication checks and an additional R03 plan check.

**--scope both-orders** adds a third fresh all-turn job with reversed history. **--scope all** and **--scope reverse** check only their respective full jobs. The optional **--ctx 1048576** or **--drafts** selects a separate profile. No scope authorizes a submission. A scoped match does not establish serving concurrency, speed, or a full-context generation.

The four-turn probe covers only A0/B0 and a 1024-row shared hit. Both prompts fall below the 2048-token far boundary. Even a successful probe leaves the historical far-context failure open. A complete forward and reverse sequence needs 58 turns including the probe, 52 cross-job comparisons against the first matching control, and restored-row totals 1024, 11008 and 7936. The gate rejects overlapping HTTP intervals. This is intentionally a serialized cache experiment.

In the 29 December CPU rerun, the native synthetic-page test and synthetic HTTP records passed these checks. The archived results are in the private certification build tree under raw/boot1511/g5-reverse.log and raw/boot1511/g5-suite-v7.log. The independent re-review in raw/boot1511/audit-g5-v2.log found zero P0 and P1 issues for the conditional probe. Its two lower-severity findings led to the occupancy and interval checks above. No GPU verdict follows from this evidence. A subsequent guard change requires a separately sealed and reviewed package.
