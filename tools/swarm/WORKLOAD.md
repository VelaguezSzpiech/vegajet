# Local swarm scheduling

The four delegates and the wave router share admission across processes under the same user and state directory. Pi swarm_run uses the same CLI. Requests sent straight to a model HTTP port by unrelated software bypass this scheduler. The scheduler has no authority to start a model, change hardware limits or replace GPUQ.

Use `swarm metrics --seconds 300` or the router's `GET /metrics` to see completions, current active and waiting requests, and a current hardware sample. Start a router only when needed. `swarm-delegate --router` requires a running router and backend and fails if the router is absent. Session lanes and explicit profiles stay pinned. DeepSeek requires explicit selection.

The admission ceiling follows the server profile, up to 4 Fast or 10 Swarm Nano slots, 4 HY4.1 slots, 16 Qwen4 slots or one DS41 request. A 429, 503 or reported pause above 10% of service time lowers concurrency. Clean completions recover it. The feedback expires after 60 idle seconds. High HBM, junction or low free VRAM reduce admission at submission. Large requests use a size heuristic to stagger prompt ingestion. Within a five-second fairness window, small jobs and jobs sharing a prefix with an active request get preference. This estimates prefill demand from bytes. Only backend cache counters indicate a hit.

The count-only database lives under `$DEV_BULK/swarm-work/metrics-UID` with a user-state fallback. Set `SWARM_STATE_DIR` consistently to override. Events expire on writes after 24 hours. Active rows contain a prefix digest, process identity, request size and timestamps. The database excludes text and token IDs. Run directories can contain task material and model answers.

## Choosing the work

- Start with a warm model. Keep common text byte-identical in `--context`. Put varying items last.
- `swarm fanout --effort auto` uses high effort with a verifier. Relay increases to max after failures and stops after three consecutive failures. Explicit effort is preserved. The ordinary default remains max.
- Fanout and relay write failures.jsonl for a deliberate `swarm escalate --failures FILE --to-model MODEL --workers N --out DIR` wave. Escalations preserve input order and require independent verification.
- The installed nano-loop defaults to Turbo. Use `--q8` for Q8. At up to four lanes it selects Fast when starting a server, and reuses a matching warm swarm. Checked map jobs with `--effort auto` start at medium and retry at max. Each completed single item frees a slot while its answer is being checked.
- For independent non-sensitive items, opt into `nano-loop map ... --batch-size 5 --check 'checker {} {item}'`. The two placeholders are paths to the answer and original input. Use a meaningful checker. Grouping requires 50 first-pass verified single answers, exact agreement on all 50 grouped answers, a second checker pass and lower elapsed time. Each subsequent answer must pass its own check. Malformed groups or failures trigger singleton fallback within the retry budget. No cross-session merging occurs. Leave grouping off for unrelated or confidential inputs.

For evidence on choosing Nano for checked terminal and coding work, see the
[OpenEvals v0.3 quality comparison](../../docs/models/MISTRAL5_NANO.md#external-agentic-quality-openevals-v03). It is not a native throughput ranking. Include the relevant excerpt in the loop’s task context when workers need it; do not change pinned model choices on its basis.

## Interpreting the numbers

Queue time measures admission only. Service time includes the HTTP call and any waiting inside the backend. Active rates use native counters when present. Nano generates its first token during prefill. Missing timing fields are null. Streaming metrics need events containing usage or timings. Window output counts completed calls, including reasoning if counted by the backend.

For verified tasks compare accepted results per minute using the same evidence and checks. The per-board-hour rate divides by elapsed time and visible card count. Whole-board joules are estimated from sampled power for all visible cards, including concurrent jobs. They are unsuitable for attributing cost to a particular process on a shared machine. These operational counters do not replace per-kernel MRI for a speed benchmark.

## Local checker availability

The installed nano-loop checks Bubblewrap startup before inference when a command verifier is requested. AppArmor on this workstation denied the sandbox's network namespace setup during testing. The preflight stops the run before spending tokens. No network or sandbox restrictions have been relaxed.

For line-oriented reference tasks, `nano-loop map RUN --task task.txt --items items.txt --expected answers.txt --batch-size 5` uses an in-process exact text comparison, without executing generated output. Supply one reference line per nonempty input item. The checker keeps references out of prompts. Reference comparison uses the extracted answer after the usual answer-tag and trailing whitespace normalization. Batch trials use the same verifier on both paths.
