# Bounded raw serving on the unified HY41 host

This is private CPU work. No benchmark or hardware clearance follows from these tests. The tagged protocol supersedes the first untagged build. Keep both untagged binaries offline. Shared engine sources, the workstation guard, the installed service and all sealed packages remain unchanged by these build scripts.

## Native integration

The parent is `slots/stripes-v4-p1`. Its complete 5,305-file source manifest has SHA-256 `ac6170ec79e79ce71708989e1b5673ed61e78dd45a1f8f677febae62b242777e`. The two reversible increments live in the private source copies only. The first uses `patch.py` and the existing queue, wire, arena, stripes and C++20 hand-tuned launch path. The second uses `tagged/compose.py`. It changes only the private request and response headers and adds a bounded tag table. Neither increment changes a kernel module, weight, tokenizer, thermal guard or monitor.

One warm TP3 model admits two replicated Q8 homes or four hybrid Q8 homes. In the hybrid layout the reader keeps replicated slot zero. Owners of whole packed sparse layers rotate across three ranks for the other homes. Decode issues a single merged target pass for all runnable sessions, at their own absolute positions. Distinct slots have independent token vectors, Engram histories, persistent caches and cancellation. The reader runs one prefill at a time and yields a target pass before taking the next prompt. There is no claim of overlapping prefill kernels. A width claim must use common measured decode steps. The first token for an earlier session can precede a later session's START.

A transfer moves an occupied slot zero into an idle home before another reader starts. At a full device fence the copy covers the window and raw rings, near tiles, written packed pools and complete index keys. The striped path validates the entire copy sequence against frozen source and destination maps before emitting owner-local writes. On reuse a separate clear covers all persistent allocations and padding in at most 4 MiB blocks. Only the owning rank may clear a mapped packed layer. A changed row-to-home map invalidates cached launch lists and merged address checks. A failed rank or stale lease aborts the transaction. The token for a cancelled row is suppressed even when STOP arrived in the pass.

## Fixed admission

- The private engine's first option is `--slot-width 2` or `--slot-width 4`. Append `--check-bounds` to the canonical native argument vector from the stock `Engine.start`. It already supplies `--serve IN:OUT`. IN and OUT must be distinct blocking FIFO descriptors at least 3. No `--case` or `--arena` is accepted in this mode.
- Require the stock 6n paired guard and the shared GPU admission path. The per-request cache is off, the context is 262144, and the cache format is Q8. Use one fixed TP3 arm, all layers, router BF16, the table and table copy, prompt way 31, 128 rows, limit 512, and the stock resident Q8 draft assets. Decoding uses only the target. No overlay, alternate sampling or draft proposal is permitted.
- Required environment settings include `HY41_TRACE_COMMITTED=2`, `HY41_RESET_FAR_PADDING=1`, `VJ_VA_SLIDE=1`, `VJ_HY41_RMP=1`, `VJ_HY41_FAR_QUERY=1`, `VJ_HY41_DIRECT=4`, `VJ_HY41_LOAD=fast`, `VJ_CODE_VRAM=1`, and `VJ_VRAM_KERNARG=1`. The launcher supplies the live pulse socket, job, heat frames and card visibility. The private adapter removes `VJ_HY41_FAR_ONE` because singleton rows must use the same validated compact lists. Reject `VJ_HY41_EARLY_CHECK`, `ROOM_COUNT`, `HY41_BEST`, `HY41_OVERLAY_BASE` and `LD_PRELOAD`.
- Prompts must have 2049 through 258048 tokens, reserving 4096 tokens at maximum depth. Accepted output budgets are 12, 24, 512 and 4096. The separate 250000 + 8192 depth case is outside this diagnostic's admission. The native 1048576 mode and its original profile remain separate and unchanged.
- `native_proof.native_command` supplies the exact native argument vector for CPU comparison. `native_proof.inventory` checks the module inventory against each pinned file. Registration order is 182 decoder modules per rank followed by 15 prefill modules per rank, 591 total. Expected canonical SHA-256 is `e036f983a73e4b892e2aea9791804e903fc99fa47e5bef047869091ccce9a137`. The prefill copy of `vj_hy41_far.hsaco` remains packaged. These are expected registrations. A live proof still needs the actual child records in the sealed channel.

## Tagged native protocol

Each generation uses one increasing decimal ID, starting at 100000000000 and increasing by one under the Python writer lock. The suffix is a fresh, independently drawn 32-character lowercase hexadecimal tag. Write the space, tag and newline atomically, along with any remaining prefix that fits in the same pipe write. Each STOP is an atomic command with its own tag. The service never publishes raw tags to the lifecycle ledger.

```text
GEN id budget 0 120025,120000 N token0 ... tokenN-1 off gen_tag
STOP id stop_tag
READY 262144 width
READ id done N elapsed_ms gen_tag
START id 0 prompt_ms miss gen_tag
TOK id token gen_tag
END id length|stop|rejected rounds 0 0 decode_ms gen_tag
END id cancelled rounds 0 0 decode_ms gen_tag stop_tag
```

The native owner stores the GEN tag until END and acknowledges the first applicable STOP. Late STOP after completion cannot recreate state. A poll processes at most 32 frames. Four active homes and 12 pending requests plus a complete poll bound the table at 48 entries including unreported denials. Missing, malformed and ambiguous tags fail closed. Only READY is untagged. Reply validation must match the request tag and any applicable STOP tag. Publication timing alone failed an independent faulty-peer test and the earlier untagged version is withheld.

READ advances exactly 128 rows or the final tail. START gives integer milliseconds since LOAD, including any home reset, reader work and snapshot. TOK includes the model's actual stop ID. Rounds count completed token-to-token intervals, so the value is zero for zero or one token. Decode milliseconds use the difference between the last and first completed target fences for that request. Reader waits, peer transfers and pauses between those commits are included.

`HY41SLOT` records READY, ACCEPT, LOAD, READ, START, MOVE, STEP, TOK, END and DRAIN. STEP records the lease epoch, active width, monotonic begin and end in nanoseconds, and the ID, generation, slot and input position of every launched row. TOK records the corresponding output position, one greater than the input position. Unassigned requests use slot 4 and generation 0. A completed reader emits native `HY41V2` ranks, tiles and selections. Trace events may interleave by native case `ask-<id>`. Group them by ID while preserving line terminators and order, then validate each independently. STOP before reader entry has a lifecycle END only. STOP after a partial reader emits PREFILL_CANCEL at the last completed tile. A zero-token cancellation after a complete reader uses the recompute position. An active EOF drains without attempting to write to a vanished peer. A truncated frame on EOF is an error.

## Native verification

The adapter must close the request pipe while idle for an orderly stop. It must keep the response reader and observer alive until native teardown completes. TERM, INT and guard stops are interruptions. They cannot establish a clean drain. After DRAIN a successful engine emits a positive launch-address count, followed by any walk checks and all 36 peer buffer releases at width four.

Use the unfiltered line stream from native stdout for the observed run. Each key in the expected map is the consecutive integer assigned by the request writer. The value carries the actual input IDs and requested budget from the client. A reference is the corresponding serial record returned by the existing strict raw parser after validating the separate stock run.

~~~python
from ledger import Request, read_ledger

expected = {
    item.native_id: Request(item.input_ids, item.budget, "complete", item.serial_record)
    for item in prompts
}
with native_log.open("rb") as lines:
    report = read_ledger(lines, expected, width, on_trace=compare_http_ids)
~~~

The optional callback receives the integer ID and parsed raw record. Bind its rows to the HTTP token IDs including EOS. Recompute final text using the same stock tokenizer and framing. A queued cancellation before reader entry has a lifecycle END only. Its expected reason must be cancelled and its serial reference absent. A full reference compares every typed field, including rank words, end reason, reader result, 252 cache tiles and six selection vectors. An omitted reference keeps all_exact false. allow_fixture=True requires the explicit synthetic marker and suppresses throughput fields. The verifier never grants hardware certification.

The verifier streams one line at a time, keeping trace lines only for occupied homes. It checks every epoch, reuse generation, input position, queue limit, every reader boundary and the complete row list before any token commit. A fully committed pass contributes to common_runs only when its width matches the requested number of homes. An interrupted or narrower pass breaks that interval. Compare first to last TP3 completion fences over a run, counting only subsequent tokens. Verify distinct client workloads and the HTTP overlap independently. A lifecycle TOK clock is captured immediately before sending the wire record. Native TTFT measures acceptance to that event. It excludes transport and client rendering, which need their own timestamps.

The numeric arena, ordered ownership, weight order and address markers are part of the native proof. Bind the executable, parent pack, module registrations, full address slide, monitor and split channels, client evidence, process status and job drain in the outer service proof. Only a fresh approved run can establish physical throughput, output parity and stability.

Use the second verifier with the original stdout and the separately authenticated supervisor stderr. Supply both as bytes or text with LF endings. The stdout argument includes the child records up to the observer channel attachments. Preserve native diagnostics, planner output, timing lines and teardown. Keep the two channels separate.

~~~python
from placement import verify_admission

extra = verify_admission(stdout, stderr, width, report)
assert extra["supervisor"]["child_launch"] == observed_launch
assert extra["supervisor"]["earliest_supervisor_exit_ns"] <= final_hardware_ns
~~~

The outer verifier must fail closed on either mismatch. The earliest possible exit carries the paired guard's 200 ms cooldown waits and subsequent 150 ms poll schedule, allowing for the clock precision and delayed interlock checks. No extra per-pulse RAS scan is inferred on this HTTP path. Outer card observations must independently cover launch through release.

The two reservation reports must be identical and bracket the server's one startup record. The server grant in the returned proof must match the eventual drained job. The foreground stream permits only those records, exact native startup and request events, HTTP readiness, an owner-requested shutdown, DRAIN, the launch-address checks, an optional contiguous quartet of Linux process memory values, any mandatory peer release and the engine's zero exit. An extra RAS line, ambiguous JSON, an unexpected signal exit or another line separator rejects the run. The parser does not grant permission to run a job or change the thermal guard.

The KFD check reuses the bounded collector's allocator replay. It requires the projected mailbox, flag and kernarg ring addresses, an admissible 48-bit CPU queue range, the aligned local slab and the ordered registrations for the peer allocations. The rounded 22 MiB CWSR span comes from this workstation's previous ring offsets. The actual unrounded CWSR size is unknown. All 17 stage records, from queue startup through the final weight order, must be contiguous. The startup minimum accounts for the shared origin of the four rounded stage clocks, the nested loading and table waits, then Q8 packing before READY. The earlier replicated pair yields a lower bound of 49.3055 s. The four-way stage values use the independently derived planner bounds until verified on the device.

The native address guard invalidates the scalar and merged launch lists whenever the ordered ID, generation and physical home tuple changes. The path never uses the plain singleton list. This distinction matters for one active session on a two- or four-home service.

| Active rows | Scalar checks per rank on a fresh binding | Merged checks per rank | Walk checks per rank | Extra four-home checks per pass across all ranks |
| --- | --- | --- | --- | --- |
| 1 | 597 | 79 | 0 | 216 |
| 2 | 1194 | 445 | 41 | 396 |
| 3 | 1791 | 445 | 41 | 576 |
| 4 | 2388 | 445 | 41 | 756 |

Walk checks are included in the merged count. The replicated service has no extra routing checks. The four-home path checks each routed kernel again on every pass, including cancellation in flight. Its 36 peer allocations must be released after all launch checks.

## Retained CPU evidence

Paths below are relative to `/srv/dev-bulk/builds/hy41/cert-1229-1229/slots/serve`.

| Evidence | Result |
| --- | --- |
| `identity-v1/native.json` | Historical untagged `host-a1` and `host-b1` match byte for byte across ten objects, executable, source and manifest. Executable SHA-256 `24ed1d3bb0987e985ef6d9dbfcf6e44f5ffa1f1bf4842206bdcb66a023abba77`. |
| `proof-v1/evidence.sha256` | SHA-256 `88e64a5b85cc9804c318b5443725a300ec773ce8f2ac0882a28a7bcaa2890639`. Optimized and ASan/UBSan CPU graph reports match. Tested all 3 and 15 active masks, 1296 rank builds, 1562976 scalar launch descriptors, 976752 merged descriptors, 4320 gather barriers and 846 rejected endpoint or lease mutations. Maximum legal input position was 262142. |
| `tag-source-a/verified.sha256` | Source-only tagged increment `86c381568a9e0b7b19f3a921df5ad0e32530fe96f241aac95c8b3abc82b53a1d`. The launch and cache graph sources are byte-identical to the graph proof. |
| `identity-tag-v1/native.json` | SHA-256 `2fe126d743d5a79ecf62afe6c3dc8acb24e4a8744153864cccb5375de2da27fd`. `tag-host-a1` and `tag-host-b1` match across ten objects, binary, runtime, manifests, module inventory and generated source. Binary SHA-256 `ceaa1d3d0fc7d1a6da40b13afc23839905f6e32361e157d10435ed1d05445fc3`. Runtime manifest SHA-256 `fb138d1d6a058ba7a199523bbb1257953d0d50ba94274b316d694804387e7470`. |
| `tag-proof-opt-a/evidence.sha256` | SHA-256 `68d38f32989bd23990d2d60c069040f28f69cdfd827f4823e2cb57f50134a238`. Actual Python request transport and native loop, synthetic ranks and virtual device addresses. Checked all 48 table entries, 10000 releases, 19 malformed frames, five denials, a 1806415-byte fragmented command, 60 late STOPs, queued cancellation, active EOF, both EOS tokens, 42 requests, 27994 committed fixture rows and four active-home relocations. |
| `tag-proof-san-a/evidence.sha256` | SHA-256 `ef545c80096586ea7a19c1f4c04de734e32b2bd7af0a223c8f52cd86424f104a`. ASan and UBSan passed. All qualitative control counts and observed wave widths agreed with the optimized test. |
| `ledger-v5/result.json` | SHA-256 `62a519cc8a904344d167a96babc698c4cbd336870908c4b1fee54eb7f856807d`. The complete CPU run including the synthetic driver used 65832 KiB peak RSS. Rejected 78 trace, 198 admission and 18 multi-client routing mutations. |
| `exits-v1.log` | SHA-256 `2b7a0ba0447bc2c8a486b2377c55daeb753be836ba92b9756f49e78acfcfc0ce`. For each of the two optimized and sanitizer runs, rejected 23 invalid terminal sequences and checked actual queued cancellation, active EOF and the split maximum-length frame. |
| `archives-v1.log` | SHA-256 `2876992dcd59bfc49f60772730b7b1d5ca3caff8c8484c07acf1a1c558e5c4c8`. Replayed eight earlier serial controls and two earlier interleaved records. Exact raw parity for the two historical batch records, 14 rejected mutations. Those hosts predate the tagged service. |

The full-depth fixture observed 4095 common passes with two active rows and 4093 with four. It used synthetic completion data. The graph checks plan against the actual GGUF header and compare kernel arguments with independently rebuilt single-row lists. They do not execute device kernels or establish target output parity, throughput, stability, long-context retrieval, coding quality or certification.

The additional counter proof is in counts-v1/evidence.sha256 with SHA-256 666615623571e9888e251ce75cc2f1f8394965017c68f93023c70ca637a2653e. Its instrumented graph matched the original graph log after removing only the additional counter lines. It covers both relay-age settings. The revised shutdown adapter from sealed-tag-a3 passed the same 42 requests and 294 ledger faults. The retained ledger-v6/result.json has SHA-256 d422b209b4fa999acdc98800a1b84207a18799b12c7f9e12da5ce574e598fd53, with a CPU peak of 66592 KiB.

The sealed-tag-a4 and sealed-tag-b4 package inventories both have SHA-256 cce020a878f98a50072985d7964c2172fcfea2d09402530ae333208d5600d576. The newer adapter from the retained a4 image also passed all 42 requests and 294 ledger negatives, including the 258048 + 4096 vectors. The ledger-v7/result.json digest is bb6ad3d8a0ef58299b9fa168a5f8c6902330a55d9d94fb82055a24b78e7ddcbb. Peak CPU RSS was 67240 KiB. This replay imported the exact stored adapter, regardless of subsequent development changes to the worktree.

The placement-v7.log digest is 4a8f60f6b34df677f11206a48eeb593037f748e76602bcbf1e995923210d04e7. The verifier rejected 451 altered receipts and checked the retained serialfour1a supervisor's 814 publications, nested child diagnostics and 591 module registrations. The address, layout and foreground control cases kept all modifications in memory. Their 60783 two-home and 3728559 four-home address checks are derived counts for the CPU fixture schedules only. They are not observed hardware launch counts.

## CPU reproduction

These scripts take fresh output directories below the campaign's `slots/serve` bulk tree. The host builds and sanitizer variants consume a coordinated heavy slot. No script starts a worker on a device.

```bash
S=/srv/dev/projects/vj-hy41-cert-1229/tools/hy41/slots/serve
B=/srv/dev-bulk/builds/hy41/cert-1229-1229
O="$B/slots/serve"
bash "$S/build.sh" "$B/slots/stripes-v4-p1" "$O/first-rebuild" host
bash "$S/build.sh" "$B/slots/stripes-v4-p1" "$O/second-rebuild" host
python3 -B "$S/native_proof.py" "$B/live6n-readonly" "$O/first-rebuild" "$O/second-rebuild" "$O/rebuild-proof"
bash "$S/check.sh" "$O/first-rebuild" "$O/graph-recheck" "$O/inputs-v1/independent.py"
bash "$S/tagged/build.sh" "$O/first-rebuild" "$O/tag-rebuild-a" host
bash "$S/tagged/build.sh" "$O/first-rebuild" "$O/tag-rebuild-b" host
python3 -B "$S/native_proof.py" "$B/live6n-readonly" "$O/tag-rebuild-a" "$O/tag-rebuild-b" "$O/tag-identity"
bash "$S/tagged/check.sh" "$O/tag-rebuild-a" "$O/tag-opt" opt "$O/tag-proof-opt-a/independent.py"
bash "$S/tagged/check.sh" "$O/tag-rebuild-b" "$O/tag-san" san "$O/tag-proof-san-a/independent.py"
L=/srv/dev/projects/hy41-flash/light.sh
"$L" python3 -B "$S/test_ledger.py" "$O/tag-opt/check-driver" "$O/ledger-replay"
"$L" python3 -B "$S/test_exits.py" "$O/tag-opt" "$O/tag-san"
"$L" python3 -B "$S/test_archives.py" "$B"
bash "$S/count_checks.sh" "$B" "$O/count-recheck"
"$L" python3 -B "$S/test_placement.py" "$B"
"$L" python3 -B "$S/retained.py"
```

The historical first two builds intentionally require the archived untagged transport for the old CPU tests. Rollback uses the original sealed stock host, adapter, manifest and guard together, after draining and independently verifying the release. Never mix old and new wire versions.
