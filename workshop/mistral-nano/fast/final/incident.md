### Transient stop during the installed client tests

After the Q8 Pi turns, recall, HTTP toggle and direct delegate checks, the monitor stopped the service on a stale telemetry reading. The next Pi SDK request found no listener. GPUQ recorded a stale or invalid heartbeat and reported all cards clear. The queue's audited helper classified it as transient, passed preflight and cleared the latch once. The audit ID is `HOLD.cleared-1798516230`. No thermal trip or memory error was reported. The Q8 engine released three queues in 122 ms with zero release errors. The last VrMem1 sample was 114. The separate log of the failed tool call is retained.

The Q8 engine reported 246.011 seconds of cooling over the lease. The growth request accounts for that total to within 53 ms after subtracting active prefill and decode. All eight sampled threshold readings fell during that request. The 14 long-context Q8 Pi turns reached a sampled peak of 117 on VrMem1 and 59 °C on HBM. The 256-token cap applied to hidden plus visible tokens. Eight Q8 turns produced only hidden tokens under that cap. The normal client budget is 16,384. No capped thought counts as visible throughput.

The evidence is in `final/logs/fast.log`, `final/proof/fast-health.json`, `final/proof/fast-tool.log`, and the four `final/proof/stop-*` records. The engine sample timestamps and raw guard peaks are retained separately.

### Why the test hook fixes one header

The original recorded header identifies the model as “Nano fast”. The first Turbo service recovered all six facts by HTTP, then Pi’s “Nano fast-turbo” label changed the first block of the system prompt. One request began an uncached read. The lease budget refused the second. I stopped that load after the refusal. No Pi result from this attempt appears in the cache or speed tables. The server drained with zero errors in 129 ms. The record is in `final/logs/turbo-header` and `final/proof/turbo-header`.

For the two additional Concise cache checks, the test hook validates the exact system prompt, fixes just the displayed title, pins the 256-token limit and aligns client start times. The profile, weight and adapter selections still go through the installed server. Ordinary users get a cache hit only for an identical token prefix. A different Pi profile, directory, message or system prompt can require a fresh read. The benchmark preloads contain the controlled document only.
