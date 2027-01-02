# HY4.1 Flash on three MI50s • 29 December 2026

**Outcome** — Private engine and tooling checkpoints saved. The original 55-experiment, 30-configuration campaign remains open. This session did not certify a speed winner, four full 262K histories, two 1M sessions or eight 262K sessions. No remote push.

[Final stock pilot and work per hour](PILOT.md) · [Hardware chronology](HARDWARE.md) · [All 55 dispositions](findings.tsv) · [All 30 capacity rows](capacity-admission.csv) · [Forecast comparison](forecast-comparison.csv) · [Reproduction and holds](HANDOFF.md)

## Where the session ended

**56 of 60 tasks passed.** Independent regrading confirmed 20 of 24 executable coding tasks, all 12 tool workflows, all 12 reasoning tests and all 12 document tasks. The full 44.05 minutes yielded **27.24 verified coding solves/hour** and **76.28 total solves/hour**. One fix passed only 2 of 11 checks. Two fixes and one feature ran out of the 4096-token budget. Those three used the entire budget for reasoning. No retries were made.

| Final stock pilot | Passed | Peak per task, tok/s | Pooled decode, tok/s |
|---|---:|---:|---:|
| Code fixes | 9/12 | 210.95 | 77.61 |
| Two-file features | 11/12 | 199.74 | 67.33 |
| All coding | 20/24 | **210.95** | **71.34** |
| Tool workflows | 12/12 | 222.54 | 208.79 |
| Reasoning | 12/12 | 227.99 | 206.47 |
| Documents, 32138–32267 input tokens | 12/12 | 167.59 | 64.83 |
| Full pilot | 56/60 | 227.99 | 77.37 |

These rates count native commits after the first token, including EOS. The single fastest call was a 58-token tool turn at 258.01 tok/s. The fastest correct fix used a 204-token input and emitted 423 tokens. The 24 coding prompts were only 201–241 tokens. The 190 tok/s sustained coding target remains unverified. The pooled rate includes failures and pauses. The API delivered 27.04 emitted tok/s over call time and 23.69 over setup through drain. The 84 model calls consumed 405137 input tokens and emitted 62625 tokens, 96.48% attributed to reasoning. The document tasks used 60.13% of all time. These observations highlight the cost of prompt reading and reasoning in this workload. No settings were shortened.

The pilot used the stock 262144-token Q8 setting with one client and 4096 output tokens per task. The result is a baseline from a single run, with zero comparison pairs. It cannot certify a relative speed improvement. A separate reporting bug assumed every lease had pairs. The fix preserved the original observation-only receipt and the official grades. The corrected report and the independent timing calculation agree. The isolated coding task windows alone imply 95.21 coding solves/hour. That smaller denominator omits other work, so it is excluded from the headline result.

HY41 shut down cleanly, the previous private stock package was restored and both seals verified. The blower was returned to automatic control. The local HY41 endpoint remained offline. Another project's Qwen reservation took the shared cards after release. No other workload was changed.

## Owner requests and decisions

| Request in order | Action and result |
|---|---|
| Execute the complete campaign, repeated twice | Read the frozen plan, implementation, results and forecasts. Kept stock and overlay, raw and drafted, Q8 and Q5, software tests and hardware evidence separate. Used the unified project and private branch. Tracked all 55 IDs and all 30 rows. The ledger records varying evidence levels. |
| Raise Card 48's VrMem1 threshold after the earlier trip | I made no threshold increase. The owner's independent external change to raw 133 was already in effect. The campaign continued with its stricter 122 pause, 116 resume and 126 stop. I never cleared the thermal trip. |
| The hold was gone, continue, and all cards should be present | Verified hardware identities, guards, telemetry, advisory queue state and actual grants independently. Two boots showed only two cards. The missing PCIe branch returned after a power-off. All later device work was authorized through gpuq. |
| Did the GPU get fixed? | Card 48 returned with its expected identity and participated in real TP3 work. I did not perform a hardware repair. The root cause and long-duration reliability are unresolved. |
| What speed are we getting? | Separated short decode, prompt processing, API throughput, simultaneous work and solved tasks. Tables below and the pilot report show the different denominators. |
| Finish cleanly with limited budget remaining | Stopped the external and local engineering lanes, saved unfinished variants privately and retained the active stock pilot for completion. |
| Finish this run only and save the verified result | No new GPU experiment, server, retry or confirmation was requested after this decision. The final pilot was subject to a separate regrade and receipt check. |
| Explain the active work, list maximum speeds and configure Pi and skills | Added Pi's local selector and a shared reference to eight relevant skills. Verified Pi registration offline. Preserved unrelated projects and the previous general-purpose model. |
| Keep the GPUs idle after the pilot | No HY41 server is configured to start automatically. No model was loaded to test the Pi integration. The workstation queue is shared. Other users' reservations remain theirs. |
| Give the full session breakdown | This report, per-task rollup, source checkpoints and linked evidence form the local deliverable. |

## Measured speed table

All speeds below are tokens per second. A maximum refers to an observed sample at the stated workload. A pooled rate is total output divided by the specified elapsed time. The older data used different builds or weights. A 1M allocation describes available room. Actual input length is reported separately.

### This session

| Workload | Raw or direct | Drafted or routed | Interpretation |
|---|---:|---:|---|
| 80 input, 64 generated, 1M allocation | 144.5 max | **187.4 max** | Q5 short controls. The 187.4 run was between 143.9 and 144.0 raw controls |
| 8192 coding input, 512 output | 115.5 max | **166.4 max** | Three predeclared brackets. All 512 IDs and aligned rank scores matched within each bracket |
| Same 8K coding blocks | 111.90 median | **141.93 median** | Pauses included. Drafted request median 16.53 including prompt work. The median paired time reduction was 18.65%, 95% block interval −23.60% to +77.82% |
| 65536 repetitive input, 24 generated twice | **111.0 max** | — | The other raw pass was 106.6. Reads peaked at 275.8 input tokens/s |
| 120 diagnostic turns per route | 184.18 | **197.74** | Pooled native post-first committed IDs per decode second, including EOS. Mixed short tasks and reasoning settings |
| Same diagnostics across HTTP calls | 63.68 | **67.76** | Emitted IDs per summed API call second |
| Same diagnostics across full supervised time | **33.35** | 31.64 | Includes setup, cooling, idle time and drain. The router had the higher native rate and a lower full-run rate |
| Two private slots, native target only | 120.12 aggregate | — | 12 common output steps, short histories |
| Four private slots, native target only | 65.15 aggregate | — | 12 common output steps, short histories |
| Two private HTTP clients | **117.24 aggregate** | — | 58.62 per client. 44 joint commits over 375.305 ms |
| Four private HTTP clients | **79.02 aggregate** | — | 19.76 per client. 72 joint commits over 911.145 ms |
| 258048 input, Q8 | — | — | Refused by the guard during prefill. No eligible measurement |
| 520192 and 1044480 occupied input | — | — | Prepared offline. Hardware speed unverified |

For the native and HTTP multi-client measurements, one process reserved 262144 tokens per slot. The actual inputs were 2177–3497 tokens. Prefill was serialized. A joint-only measurement excludes partial-width work, queue and setup. The HTTP probes matched the serial references, including 144 committed IDs and 432 rank-word comparisons across both widths. The true 210 aggregate target remains open.

### Earlier evidence preserved separately

| Earlier case | Output | Qualification |
|---|---:|---|
| 128 input boundary case | 304.7 | Only 12 tokens, a repeated diagnostic. This is the largest short boundary rate in the archived 69-request file |
| 8192 copy-heavy prompt | 240.2 | Drafted, 128 generated, highly repetitive. Exclude from coding projections |
| Short CSV task | 182.7 drafted max, 140.8 raw max | Medians 159.5 and 94.2 across five alternating blocks |
| Short math | 167.5 | Best archived math sample |
| 8K first answer | 162.7 drafted, 114.7 raw | Previous installed performance run |
| 64K first answer | 142.8 drafted, 98.4 raw | Previous read rate 264.7 |
| 200K first answer | 137.1 drafted | Previous read rate 234.4 |
| 258048 stock recall | 157.4 drafted | Seven of seven codes, 41 output tokens, 226.8 input tokens/s. This old test did not reach the final context position |
| 980K first answer | 111.5 drafted | Previous read rate 225.7 |
| 980K follow-up | 96.3 drafted | 399 output tokens, 224 rounds, 18.491 ms/round |
| 1, 2, 4 and 8 callers sharing one generation lock | 101.27, 109.45, 100.31, 101.78 aggregate | Historical burst wall rates. No simultaneous target decode established |

Sources include [original results](../RESULTS.md), [archived per-request observations](../results/main.jsonl), [installed run notes](../../HANDOFF.md), the [original forecast assumptions](../NEXT-SESSION.md), and the [current hardware log](HARDWARE.md). The latest 8K median is 29.37 below the lower 171.3 forecast and 54.07 below its 196 upper case. The forecast excludes pauses and uses a different input. There is no defensible full-depth forecast error yet for 262K, 512K, 1M or four 262K agents.

## Engineering changes and evidence

1. **Thermal and launch safety.** Connected Card 48 by UID, validated timestamps and both watcher files, and checked temperature, RAS and launch chronology through startup, prompt reading, generation, cancellation and drain. Strict checks reject duplicate counters, missing cards, stale samples, changed files, wrong modules, impossible signal timings and altered receipt data. The alternate C++ reader still refused four of 103005 passive file probes. Its exact build is held for a future controlled hardware canary. It has not been made a production default.
2. **Reproducible unified builds.** Used the private C++20 VegaJet Spine v2 path and the installed tuned HY41 pack. Two clean builds matched the library, two test binaries, indexer, host, manifests and all 198 existing HSACOs. The normal device load registered 197 modules per rank. Using a source-derived HIP compilation ID fixed an artifact difference while preserving instruction and read-only sections.
3. **Determinism.** Warm requests at 2633 and 3497 tokens originally repeated IDs while all 36 aligned rank words changed in each case. Resetting unused far padding recovered the cold results in those controls, including the sampled tiles. Resuming at the aligned 2560 checkpoint repaired the five-case prefix control. Earlier nonaligned restore paths remain excluded.
4. **Caching and reading.** G checkpoint collection passed 52 exact comparisons in 58 raw turns including reversed order. Normal sessions had 14 hits in 18 opportunities. Loads transferred 2.826 GB in 1.192 s. Captures transferred 4.019 GB in 3.422 s. The direct final-reader substitution preserved nine IDs while changing all 27 scores, so it was rejected. Numerical changes to attention and split reductions stay outside the exact path.
5. **Decode candidates.** Implemented indexed copy, shared screening variants, selector and module binding, a suffix implementation, width and confidence controls, diagnostic counters and earlier CPU replay tests. D01/D02 still need the exact threshold and long-depth hardware matrix. D03–10 include CPU screens and conditional or numerical rejects. No dispatch rule was promoted from these.
6. **Tool integrity and routes.** Verified 88 expected streaming outcomes, 77 exact comparisons, two disconnect recoveries and 80 isolated actions with duplicate delivery suppression. The 168-request burst had 156 exact comparisons without native overlap. The 194-request template experiment had 180 exact pairs. Caching reduced host tokenization work without a demonstrated HTTP wall win. Direct and routed diagnostic outputs matched on all 120 turns with 96 passes per route. The separate repeated two-tool workflow had 12 valid causal actions across six runs. Reasoning-history comparisons were kept in the quality track.
7. **Concurrent work.** Implemented independent mutable state, striped far storage, explicit admission, concurrent target steps, separate HTTP callers, response timing checks, rollback and serial matching. Four prospective variants passed CPU controls. Only short two- and four-client probes have hardware proof. Full-depth serial references, mixed arrivals, long churn, soak and ablation remain outstanding.
8. **Weights and speculative training.** Screened Q01–06 against real layouts and dequantization requirements. Changed types or missing kernels block valid measurements. Q07 has a capture/export path and synthetic TorchSpec smoke only. The older Q08 overlay omitted 4524 of 4863 planes. The repaired 339-tensor overlay was assembled from both verified shards and checked independently over all planes. It remains separate from stock with no quality promotion.
9. **Tools and audits.** Used VegaJet and hillclimb workflows, IronGate controls, MRI export of historical traces, KB checks, playbook, ceiling, CPU coordinate sweep and dispatch screening. Factory, warm arms and suite dry runs are planning evidence only. The unified CLI plan, isolated onboarding, strict verify controls and actual routed requests were exercised. DeepSeek quota exhausted during the campaign. Astra and independent verification continued on isolated scopes. Raw U4 and activation reviews closed their P0/P1 findings. The combined campaign has no global zero-defect verdict.

## Pi, skills and operating state

* `pi-hy41 --check` checks the existing registered profile offline. `pi-hy41 --check-live` issues only read-only loopback health and model checks. `pi-hy41` launches a client for an existing stock endpoint. `/hy41` selects it between turns in Pi. Existing sessions can use `/reload`.
* The endpoint is `http://127.0.0.1:8100/v1`, model `vegajet-hy41/hy4.1-flash`, 1048576 context, 16384 maximum Pi output. The stock pilot used a distinct Q8 262144 allocation and 4096 generation limit. Neither Pi selector starts a GPU service. The prior general-purpose Pi default remains selected when offline.
* Added the shared HY41 reference to VegaJet, agent CLI, agent audit, hillclimb, IronGate, MI50 lead, MRI export and TorchSpec. Fixed the malformed YAML description in VegaJet. All eight passed validation. Unrelated camera, film and Nano instructions remain unchanged. The live Pi process reported one registered `/hy41` command and the expected model via its offline RPC interface. CPU controls passed 25 profile and health refusals. No live generation by Pi was attempted.
* New client paths are `~/.local/bin/pi-hy41` and `~/.pi/agent/extensions/hy41.js`, linked to `tools/hy41/pi/` in the private worktree. Removing these links would remove the selectors. The underlying model entry, credentials and global default were preserved. Do not remove the private worktree while the links are in use.

## Change inventory

The [file-level change register](changes.tsv) lists 674 path entries with repository, base commit, final commit, path, insertions, deletions, modes and Git object IDs. The engine comparison spans five private commits from `0114a275` through `d926465a`. It includes 479 added paths and 159 modified paths, including ported code and tests. Existing hand-tuned kernels count as imported sources. There are also 10 shared skill paths, two ops changes and 24 pre-existing paths captured by the unexpected saves described below. The scope column keeps those saves separate. The register excludes generated work products and the reports themselves.

| Where | Contents |
|---|---|
| `core/`, `include/vegajet/spine/`, `ops/kernels/hy41/` | Shared guard changes, model-specific header and kernel sources, dispatch and layout definitions |
| `tools/hy41/campaign/` | Admission, stage verification and reversal, stock task collection and grading, timeline validation, throughput and uncertainty, tests |
| `tools/hy41/thermal/`, `determinism/`, `reading/` | Watcher and thermal tests, raw score and repeat checks, checkpoint, alignment and reader variants |
| `tools/hy41/decode/`, `trials/`, `slots/` | Drafts, exactness controls, variant evaluation, private slot memory and joint HTTP evidence |
| `tools/hy41/overlay/`, `qat/`, `quality/`, `quant/` | Alternative weight assembly, export and quality tests, format and kernel compatibility |
| `tools/hy41/pi/`, service and router code, `tests/` | Pi client and extension, request and tool handling, routes, model checks and regression tests |
| `~/.agents/skills/`, `vegajet-ops/` | Shared guidance and references, local save command correction and regression tests |

## Local history and limitations

### Evening sprint update — `175 W` operating cap, `Serve::Brake` fix & full reasoning (29 Dec, 20:10–21:05 CET)
- **Power cap locked at `175 W` (`gpuq --power-cap 175`) for now** (can be raised back to `200 W+` once workstation cooling is upgraded).
- **Why `175 W` vs `200 W`:** `200 W` was only ~2.8% faster on raw GPU compute (`463.6` vs `441.5–450.7` tok/s at 8K; `269` vs `276 ms/batch` `fence_us`) but ran HBM 8–11 °C hotter and hit the `75 °C` HBM hard stop on 32K weight-repack (`peak 75 °C HBM / 85 °C junction / 123 VrMem1`). At `175 W` with `hy41-brakefix-v3` (`29639f29`), 8K cold prefill ran at `441.5 tok/s` (`203.7 tok/s` decode, `63/71/117`), and 32K cold prefill (`pilot-document-00`, 32,151 tokens) completed cleanly at **`358.6 tok/s`** (`89.6 s` vs `124.0 s` baseline, **+38.2% faster**), `solved=True` with full stock reasoning, **`172.0 tok/s`** decode (vs `17.1 tok/s` baseline), peak `70 °C HBM / 78 °C junction / 123 VrMem1`, `0 UE / 0 DE / 0 CE`.
- **Thermal & reasoning settings:** Aligned Junction `88/78/95 °C`, HBM `71/64/75 °C`, internal `VrMem1` `131/126/133` (under untouched root `133` watcher), `Serve::Brake` `chip=84 / memory=69 / vrmem=135` (`up=2 / down=2 / rest=5`, removed `2×` 128-row sleep multiplier, kept `62/66 °C` repack cooldown). Preserved full stock reasoning (`paired.py` cap raised to `16,384`; `no_think` 24/24 coding / 1/12 reasoning and `B=512` 22/24 coding screens logged for reference only and NOT promoted). All 25 Pi readiness controls pass.

The release checkout was not used as a deployment target. Private commits on `hy41/cert-1229` include `3bb090a5` for the unified native and diagnostic work, `cb026d3b` for guarded HTTP and observer integration, `8bc8d161` for staging protection, deterministic builds, evidence and pilot accounting, `57f20b41` for the Pi clients and `d926465a` for standalone rate accounting. Shared skill commit `80feb4a` is local. The owner-level directory and report paths are in the [handoff](HANDOFF.md).

During tool discovery, `vj save --help` unexpectedly executed a normal local save of existing changes in `hy41-flash` (`c05528a`), `gpuq-coordinator` (`6d4a63f`, documentation only) and `vegajet-ops` (`c8518ab`, a results row). The older helper also wrote fixed co-author metadata. Those commits were left intact. The helper was corrected in the local ops commit `8039ddc`. Four regression tests and the read-only CLI checks passed. No active guard settings changed as a result and nothing was pushed.

The hardware setting change was external to this work. No thermal trip was cleared, no card was reset and no reboot was initiated by this campaign. The previous missing-card event remains unexplained. The saved audit results apply only to their specified versions and test scopes. Full-depth parity, repeated performance promotion, held-out confirmation, independent long-session certification and the full interaction matrix remain open.
