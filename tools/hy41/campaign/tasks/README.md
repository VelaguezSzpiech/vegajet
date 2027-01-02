# HY4.1 executable task campaign

This client connects the [frozen quality suite](../../quality/README.md) to the existing supervised HY41 diagnostic service and [attached VegaJet router](../protocol/README.md). Every run remains a single serial engine slot with 262144 Q8 context, greedy target verification, the sealed k4 draft arm, reader padding reset, and native cache off. A run cannot certify multi-slot capacity, replace a 1M recall test, install a winner or change a guard.

## Frozen inputs and grades

The control manifest is `quality_transport/controls/freeze.json` in the campaign's bulk evidence tree. Its SHA-256 is `307d402f14834a495045506f6dce731b0e3f657fc5b28e1771ee3fba0e3cacd7`. Check it against a fresh regeneration before and after each collection. The controls pin locally authored prompts, references, tests, Python, SQLite, Jinja, the tokenizer and the template. The pilot and confirmation each have 60 distinct tasks, 12 per family.

* SQLite fixes and two-file features run in fresh temporary directories through the frozen restricted worker. Partial hidden-test passes are recorded and score zero.
* Typed local tool workflows require a valid lookup and action in order, followed by a final receipt. An unexpected or malformed action fails before any external side effect.
* Checkable reasoning and document synthesis use their own reference checks. The 60 small arithmetic, codec, tool and retrieval diagnostics in `diagnostic.py` remain a separate cohort.

The 24 executable coding tasks per split measure bounded SQLite work. No result here demonstrates general repository-level coding or success on an external benchmark. Never train on either split. Keep the output directory private. The native trace contains token IDs, including tokens that could reconstruct private reasoning. Summaries contain counts and digests only.

The total allowance per task is 4096 generated tokens over all turns, two tool invocations, zero retries and 600 seconds. Cold legs include service startup and initial cooling. The frozen warm metric includes rendering, queue, transport and tool time. The additional end-to-end metric also charges cooling and grading. Retain failures, timeouts, retries, discarded tokens and missing final answers. `elapsed_solved_per_hour` for several launches divides by their summed supervised wall times. No time between launches or concurrent operation is inferred. A partial selection describes only the observed slice.

## CPU validation

Run from the certification worktree. Use a fresh private output path under the bulk tree for each invocation. The workstation's heavy wrapper bounds memory and keeps CPU work off the reserved timing cores.

```bash
umask 077
P=/srv/dev/projects/hy41-flash
B=/srv/dev-bulk/builds/hy41/cert-1229-1229
T=tools/hy41/campaign/tasks
H="$B/live5-readonly/build/engines/hy41"
D="$B/tools/new-control-run"
mkdir -m 700 "$D"
export TMPDIR="$D" PYTHONDONTWRITEBYTECODE=1
"$P/heavy.sh" python3 -B tools/hy41/quality/controls.py --tokenizer "$H/tokenizer.json" --out "$D/controls"
cmp "$D/controls/freeze.json" "$B/quality_transport/controls/freeze.json"
"$P/heavy.sh" python3 -B "$T/nativecheck.py" --out "$D/native.json"
"$P/heavy.sh" python3 -B "$T/offline.py" --out "$D/accounting"
"$P/heavy.sh" python3 -B "$T/wiretest.py" --out "$D/wire"
"$P/heavy.sh" python3 -B "$T/../check_quality.py" --out "$D/receipts" \
    --accounting "$D/accounting" --five-block
python3 -B "$T/../check_http_heat.py" --out "$D/reader.json"
python3 -B "$T/../check_held_wire.py" --out "$D/held-wire.json"
python3 -B "$T/../check_grade_numbers.py" --out "$D/grade-numbers.json"
python3 -B "$T/../check_inventory.py" --out "$D/inventory"
python3 -B "$T/../check_deadline.py" --accounting "$D/accounting" --out "$D/deadlines.json"
"$P/heavy.sh" python3 -B "$T/../check_natural.py" --first 25 --out "$D/natural"
python3 -B "$T/../check_natural_edges.py" --fixture "$D/natural" --out "$D/natural-edges.json"
"$P/heavy.sh" python3 -B "$T/../check_commands.py" --out "$D/commands.json"
"$P/heavy.sh" python3 -B "$T/../check_q08.py" --out "$D/q08-qa"
"$P/heavy.sh" python3 -B "$T/../check_prepared.py" --mode stock-diag --out "$D/prepared"
"$P/heavy.sh" python3 -B "$T/../check_collision.py" --script reset --cold --out "$D/collision"
"$P/heavy.sh" python3 -B "$T/../check_local_expiry.py" --previous 1 --out "$D/expiry"
```

`offline.py` tests the frozen grader, resume, cold charges, rejection paths, tool history and overlay accounting against scripted exchanges. `wiretest.py` runs authored replies through the archived HTTP handler and CLI attachment, including the raw token endpoint. `nativecheck.py` replays existing native logs and rejects mutated records. Older unbound counter lines only check format compatibility. `check_quality.py` independently replays the archived one-token postboot observation. It alters evidence in memory and recomputes dependent hashes to exercise lease, controller, trajectory, process CPU, timeout and measurement checks. `--five-block` runs 900 authored T04 pilot legs and regrades native records. The finalist test isolates admissions in memory. It cannot authorize actual confirmation. `check_http_heat.py` verifies the current adapter in isolation. No test in this section starts an engine, requests cards or measures model quality. Authored controls never dispatch confirmation prompts to inference.

## Guarded live collection

The live commands below require separate campaign approval and successful thermal, raw determinism and tool-integrity gates. Run them outside a reservation. `campaign/live.py` owns the preflight, approved project launcher, TP3 reservation and shutdown. A failed gate leaves the workload unmeasured. No client here releases a stop or trip. Live collection requires the paired watcher release and the exact serializer in [the release table](../protocol/pack_identity.py). The archived raw5, raw6k, raw6l and prior cancellation seals are CPU controls only. Raw5 lacks a verifiable native prefill cancellation marker. No unmarked zero-commit event or synthetic marker may substitute for a live cancellation receipt.

The held-out HTTP path checks a single JSON media type and length, matching status, endpoint-specific IDs, typed usage, cache misses and no retry metadata before normalizing the response. A hidden or contradictory template hit invalidates the run. The same parser rejects malformed numbers in nested tool arguments before publication and again when reading or grading the answer. The numeric check preserves the frozen task references, request policy, grader bytecode and full harness settings, and binds its additional source to both arms. Grade receipts from different parser releases cannot be mixed.

The approved launch always uses the existing live controller. It prepares the two independent cold tokenizers and Jinja state before admission, without rendering any task. The CPU setup interval is retained separately as `cpu_setup_ns` in the plan and final report and ends before the final startup sample. The 750 ms freshness requirement, the supervised startup time and the per-task deadlines are unchanged.

First check structural behavior on matched direct and routed slices. The first eight requests cover all four diagnostic families in both effort modes. A request has a 512-token cap with natural EOS, a 300-second timeout, and no retry. A structural match alone cannot establish task quality. Run each supervised command separately after its preceding evidence and current gates pass. `protocol/run.py` takes `--live`, `diagnostic.py` uses live collection by default and `collect.py` takes the positional action `live`.

```bash
PIN=e87958e59cc0ed527e4507eb914f8e1c968a391b9a776a01c0f20370ab0d2bf7
python3 -B "$T/diagnostic.py" --pin "$PIN" --reset --route direct --seconds 720 \
    --start 0 --count 8 --out "$B/num7n-diag-direct-01"
python3 -B "$T/diagnostic.py" --pin "$PIN" --reset --route router --seconds 720 \
    --start 0 --count 8 --out "$B/num7n-diag-router-01"
python3 -B "$T/../check_routes.py" --pin "$PIN" --start 0 --count 8 \
    --direct "$B/num7n-diag-direct-01" --router "$B/num7n-diag-router-01" --out "$D/route-01"
```

The following standalone smoke tests are distinct from the 60-ID comparisons. Use a fresh path and the shortest approved lease covering startup, work and cleanup. Live paths are **new direct children** of the campaign bulk directory.

```bash
test -n "$PIN"  # Reviewed manifest digest supplied by the campaign owner
python3 -B "$T/collect.py" live --pin "$PIN" --reset --seconds 900 --out "$B/task-first" --count 1
python3 -B "$T/collect.py" summarize --pin "$PIN" --reset --resume "$B/task-first" --out "$D/first.json"
python3 -B "$T/diagnostic.py" --pin "$PIN" --reset --route direct --seconds 600 \
    --start 0 --count 4 --out "$B/diagnostic-first"
python3 -B "$T/diagnostic.py" --pin "$PIN" --reset --route direct \
    --summarize "$B/diagnostic-first" --out "$D/diagnostic-first.json"
```

The standalone arm defaults to stock high. The other options are `--arm high`, `--arm no_think` and `--arm route`. Apply `--route direct` or `--route router` consistently across a collection and its summary. The latter attaches the actual loopback CLI, selecting `hy41-long-256k` and refusing a different model, context, weight arm, stale health, switch or teardown of the leased engine. The client never reserves a second backend. The diagnostic pack uses 120 ordered requests for 60 unique prompts. Its independent offline summary reconstructs every prompt and grade, rejects repeated ordinals and keeps the remaining ordinals visible.

For a paired experiment pass `--experiment` with the same name to every launch and summary. Frozen comparisons follow these rules.

| Name | Control | Candidate | Primary metric |
| --- | --- | --- | --- |
| T01-direct | high | no_think | solved tasks per hour |
| T01-route | high | no_think only on the tool family | solved tasks per hour |
| T02 | stripped history | preserve supplied assistant reasoning | tool solve rate |
| T04 | full rendering | cache stable system and tool-prefix IDs in the client | tokenizer CPU time |
| Q08 | stock | separate pinned overlay with `--overlay` | solve rate |

### Q08 weight identities

Q08 uses the **same sealed release** on both arms and a separate supervised launch for each. The recorded stock base, draft, engram, prompt settings and tokenizer stay fixed. The native wire label for either overlay is `uncensored`. The admitted release, payload hash, plan, report and exact loader records distinguish coverage.

| Classification | Coverage | Admitted use |
| --- | --- | --- |
| `stock` | No preload | Control on the same release |
| `hybrid-first-plane` | 3,232,665,600 bytes. The first of multiple heads on 84 of 339 rows left 551,276,544 bytes unchanged. | Historical comparison on its own numeric release |
| `q08-full` | 3,783,942,144 distinct bytes, all 4,608 heads on those 84 rows and all 255 remaining tensors | Repaired Q08 numeric release only, separate natural assessment or structural diagnostic |

The current numeric seal is `25bdd0b6c7e4eba198b753e417da28efd2415ab819040e959a83f23a0f9c7c8f` from `ras-builds/q08-num-a`. Both arms use the strict RAS observer. The original `qa-a2` seals remain available for historical trace replay only. Use `--q08 stock` or `--q08 full` consistently on both diagnostic routes, their offline summaries and `check_routes.py`, with 900 seconds for the initial eight-request slice. The direct and routed leases must have the same weight arm. The repaired release and its raw sibling cannot enter T03. The historical five-block Q08 schedule consumes only the next contiguous group belonging to the selected weight arm. `--start` cannot bypass earlier ordinals. Separate launches do not imply a same-process timing effect. The [HTTP protocol](../protocol/README.md) measures server-side template tickets and bounded retries separately.

## Paired quality assessment

Use `--quality-only` for one natural completion per task per arm. This assessment has 120 observations for a 60-ID pilot and another 120 for a separately admitted 60-ID confirmation. The order of IDs is shuffled once per split at seed 1229. Both arms use the same order. Control runs first in the pilot. The order of arms reverses for confirmation. Each launch starts with one cold task and continues warm. The default `--count 60` selects at most one arm. The engine receives the unchanged 262144-token context and each task retains its full allowance. The collector stops before a new task if the remaining lease reserve is insufficient.

The following example assumes the first launch completes all 60 control tasks and the second completes all 60 candidate tasks. If a launch covers only a prefix, append it to the full `--resume` chain. The collector derives the next ordinal. The second arm must match the first arm's cold boundaries. An extra restart leaves the comparison inconclusive. Use `--overlay` only for Q08's alternative launch and keep the same pin for both launches. Progress is ordinal-only. Incomplete comparison summaries withhold per-arm outcomes. Private receipts still retain every observed trial for audit.

```bash
python3 -B "$T/collect.py" live --quality-only --experiment T01-direct --route direct \
    --pin "$PIN" --reset --seconds 7200 --out "$B/t01-natural-01"
python3 -B "$T/collect.py" live --quality-only --experiment T01-direct --route direct \
    --pin "$PIN" --reset --seconds 7200 --resume "$B/t01-natural-01" --out "$B/t01-natural-02"
python3 -B "$T/collect.py" summarize --quality-only --experiment T01-direct --route direct \
    --pin "$PIN" --reset --resume "$B/t01-natural-01" "$B/t01-natural-02" --out "$D/t01-natural.json"
```

The `quality-inventory` directory under the campaign bulk tree records an exclusive opening and closing receipt for each attempted launch. Keep private registrations, failures, terminal records and digests together. A forked or omitted attempt, conflicting pilot, reused confirmation, altered launch order or missing closure invalidates eligibility. The confirmation reservation is shared between natural and timed modes. An unsubmitted local expiry has no synthetic native trace. Any prior completed tool calls and their costs remain recorded. A reset, truncated HTTP read or early socket timeout that crosses a deadline during cleanup retains its first failure class and timestamp. Such a failure makes the result ineligible even when the frozen trial labels the final status a timeout. The replay uses the original monotonic clock sequence, including the point immediately before a tool might have executed.

A positive pilot difference permits confirmation for a quality candidate. The exact T04 mode instead requires parity across all 60 IDs and no solve changes. Use `--split confirmation` and `--pilot-runs` with the complete verified pilot chain. Only the chosen finalist may spend the fresh confirmation cohort. The primary quality rate covers all 60 tasks except T02, whose primary rate covers the 12 tool tasks. Separate tables give all-task, 24-task coding and 12-task tool estimates with 10,000 whole-ID paired bootstrap draws. Mixed-workload solved coding tasks per hour charge the full supervised lease wall. Retries, queue time, failed attempts, launch and drain time remain in that denominator. A positive held-out lower bound can support a quality gain. This mode never promotes speed or deployment.

## Timed comparison

Without `--quality-only`, use `--start`, `--count` and `--task-id` to select predeclared ordinals. `--resume` takes preceding launch directories in chronological order. Each retained ordinal must have exactly one receipt. A cold comparison uses `--cold --count 1` on a fresh process for each of the 120 legs. Warm comparisons use three screening blocks or five finalist blocks, with 540 or 900 legs. Keep all three legs of each timed bracket on one launch. An incomplete slice cannot establish a full score. A registration or transport fault that prevents complete reconciliation invalidates the run and preserves its evidence.

`--split confirmation` requires a named comparison, five warm blocks and `--pilot-runs` listing all verified pilot directories. Keep confirmation `--resume` directories separate. Before admitting the finalist, regenerate its pilot result using the frozen executable grader and native IDs. Reject missing or duplicated tasks, changed sources, launch errors, mismatched trajectories or reordered runs. Bootstrap 10000 samples by whole task ID, averaging duplicate bracket legs before weighting tasks. T04 uses paired block medians for the primary tokenizer metric. A positive held-out solve-rate lower bound is needed for a quality gain. Faster completion needs a positive throughput lower bound and a nonnegative solve-rate lower bound. Passing the pilot admits a subsequent experiment only. Every summary leaves promotion disabled.

## Evidence

`task-plan.json` records settings, weights, route, task freeze, sources, parent receipts and selected ordinals. `tasks.jsonl` contains outcomes and hashed request histories. Each turn must match its native prompt fingerprint, budget, committed IDs, EOS, finish reason, rank bits, state events and k4 counters. A one-commit answer has no post-first-token rounds. A multi-commit answer requires a complete ordered ROWS, SPEC, optional DRAFT, SKIP and COPY sequence for the same case and arm. A positive DRAFT count binds the first five or fewer long-step positions. Keep copy and model proposal credit separate. Cancellation receives no proposal credit.

`measurements.jsonl` retains the raw process CPU timestamps used inside the frozen renderer, the original task clock sequence and the independently observed session spans. The frozen functions run with their original bytecode and isolated clock records. The first rendering through the final HTTP completion must fit inside the measured request deadline. Cold wall time includes startup. The admission frame and trial span must also agree with the captured hardware interval. `task-summary.json`, the shared `live.json` and the launch, router and drain receipts retain their own hashes. Reject stale or incomplete evidence. Never publish raw IDs, private history or bearer keys.
