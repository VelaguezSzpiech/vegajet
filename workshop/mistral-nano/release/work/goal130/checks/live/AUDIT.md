# Independent Nano live audit

Offline verdict PASS, 0 P0 and 0 P1 on a281a743 at preflight. This directory contains CPU tests and postprocessing only. The live job is managed separately by the owner.

* Both installed launcher names passed the offline argument, hash manifest, binary, session separation and engine option checks. The non-turbo entry selects Q8. The turbo symlink selects the INT8 exchange host and isolated session path. See installed.log.
* Eight JSON and event-stream in-memory response checks against 0c34362f passed, including assistant content, reasoning, EOS and truncation. Test outputs are generated IDs. The new metrics count visible IDs directly and add pipe timing. See api.py and api.log.
* The existing chat and pipe-prefix tests passed. All five throughput scorer tests passed. The scorer excludes the first generated ID from timed decode throughput, and divides visible IDs by the same full decode time. It keeps replies with zero visible IDs. See nano.log and score.log.
* All ten prompts encoded to the exact private IDs, each with a common 249984-token prefix and a distinct tail. The second turn uses the corresponding first session file. Independent retrieval prompts use 250034 IDs and allow 844 output IDs. The long tool input uses a 32768-ID document fragment and a 32857-ID encoded request. See verify_clients.py and verify_clients.log. No prompt text is saved here.
* The interleaved C++ scheduler test passed on CPU. The final group starts nine long chats and a short-context reader at the same ten-participant barrier. Only the reader waits an additional 800 ms. The resulting jobs must overlap according to pipe timestamps and the engine's first stream prefill marker.
* The independent log parser passed a W7 counter replay with synthetic request timings and rejected 15 mutations. It checks all four cohorts, lengths, unique request IDs, private lanes, exact K and width counters, cached read, visible retrieval success for every client, and all three cards throughout the run. The guard checks 175 W, 1140 MHz and zero UE/DE in monitor.telemetry. The sidecar contains temperatures and memory, the completion marker certifies those guard checks. The engine has 88/78 and 71/64 pause/resume limits. Any pause fails the audit.
* If the scheduler keeps a previous peak through a fast cached transition, repeat peak logging is suppressed. Independently, at each physical width m, a cap of c simultaneous chats would require at least ceil(sum of chat lane counts at m divided by c) launches. Every individual lane count also lower-bounds the launch count. Weight the larger bound by m and sum over widths. A positive excess over actual physical rows (sum of drafted IDs and lane round counts) disproves the assumed cap. The tool participates only in the individual lane and total row bounds.


## Live review

The initial live coordinator failed. Pi reports rc 1 at the requested length limit. Two of the first ten replies had no visible text, and Pi omitted those prior assistant turns from the original follow-up. The server correctly rejected the two adjacent user messages. The initial second-turn batch reached only eight lanes and is excluded. Its failure is preserved in original_audit.log.

The revised Nano Pi extension restores only an empty assistant turn if the local branch proves that the visible reply was empty and exhausted the token budget. No model content is invented. An in-memory Node test verified restoration for two actual session shapes, no changes to the other eight, and rejection of malformed alternatives. An independent Tekken calculation matched all ten resumed prompt lengths to their actual requests, including the two previously omitted. See repair-js.log and repair.log.

The same loaded server received ten fresh second-turn requests after the interleaved trial. Server IDs 39–48 were scored as a separate cohort. All ten had real 256-token completions and the exact Pi length-limit diagnostic. All ten were still reasoning at cutoff. No visible second-turn answer was delivered within 256 tokens. All ten first-turn replies also reached 256 tokens, with visible content on eight lanes.

| Set | Decode median / slowest | Visible median / slowest | Median cached read | Common request overlap |
|---|---:|---:|---:|---:|
| First turn | 89.64 / 88.40 | 14.93 / 0.00 | 27.249 ms | 2917.450 ms |
| Separate second turn | 85.02 / 81.68 | 0.00 / 0.00 | 91.548 ms | 3898.016 ms |

All ten retrieval clients passed all three checks. The 32857-token input required 30621.317 ms in summed engine prefill slices. The pipe request lasted 33672.180 ms including completion. It entered 1003.144 ms after the last of the nine chat submissions and overlapped all nine for 4598.558 ms. The width histogram excludes an eight-chat maximum by 298 physical rows. The coordinator's wall elapsed includes a later hold and is excluded.

Across 1611 telemetry samples, peak VRAM was 28.351 GiB, junction 78 °C and HBM 67 °C. Pause time was zero. Completion certifies 175 W, 1140 MHz and zero UE/DE. All three queues released cleanly.

The independent recovery audit passed. It preserves the initial client failure and accepts the fresh second turn only with separate client evidence. The two score outputs exactly match the owner's scorer. Nineteen recovery mutation cases were rejected. See test_recovery.log. No open P0 or P1 remained in the repaired path. This result is evidence about the measured workload. It does not claim that a reply contained prose when its visible count was zero.

Run `python3 -IB check.py ../../live/final.log ../../live/final.jsonl ../../live/retry.log` to validate the recovery. Omitting retry.log reports the original failed second turn.
