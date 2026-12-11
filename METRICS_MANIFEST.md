<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Metrics manifest (VJ-102)

What VegaJet measures, what each field is called, its unit, and where it is
produced. This is the human-readable manifest; the machine-readable
`METRICS_MANIFEST.json` and the README-count generator are follow-ups that need
code and CI (see the last section), not a docs-only change.

Sources were read at revision `74d343c`. Nothing here is a performance claim: a
field is listed because the code emits it, not because a run has been recorded.

## 1. Bench scorecard — `vegajet bench --json-out FILE`

Schema `vegajet.bench.v1`. Producer: `cli/bench.cpp`; serializer and parser:
`core/bench_json.cpp` (layout documented in `core/bench_json.hpp:12-32`). A field
the run did not produce is `null`, never estimated.

### 1.1 Identity (not measurements)

| Field | Unit | Meaning | Source |
| --- | --- | --- | --- |
| `schema` | string | `vegajet.bench.v1` | `core/bench_json.cpp:352` |
| `meta.vegajet_version` | string | binary version | `bench_json.cpp:272` |
| `meta.commit` | string | git commit or `unknown` | same |
| `meta.model` | string | model file name only, never its directory | same |
| `meta.architecture` | string | detected architecture | same |
| `meta.tp` | count | tensor-parallel width | `bench_json.cpp:273` |
| `meta.gpu_selection` | string | card ids as selected | `:274` |
| `meta.prefill_path` | string | `w4a8` or `dot8` | same |
| `meta.flags` | string | run flags, path arguments reduced to file names | same |
| `meta.executed` | bool | whether the GPU path actually ran | same |
| `meta.plan_status` | string | planner verdict | same |
| `meta.timestamp_utc` | ISO-8601 string | run timestamp | same |

### 1.2 Throughput

| Field | Unit | Meaning | Source |
| --- | --- | --- | --- |
| `throughput.raw_m1_tok_s` | tokens/s | raw decode, M=1 | `bench_json.cpp:287` |
| `throughput.pp512_w4a8_tok_s` | tokens/s | 512-token prefill, W4A8 path | `:288-290` |
| `throughput.pp2048_w4a8_tok_s` | tokens/s | 2,048-token prefill, W4A8 | same |
| `throughput.pp512_dot8_tok_s` | tokens/s | 512-token prefill, dot8 path | same |
| `throughput.pp2048_dot8_tok_s` | tokens/s | 2,048-token prefill, dot8 | same |
| `throughput.spec.<mode>_tok_s` | tokens/s | speculative mode throughput (Suffix, MTP K=n, Hybrid, DFlash2) | `:291-292` |
| `prefill_batch_m.<ppN_path>` | sequences (M) | batch size printed with each prefill number | `:297` |

### 1.3 Decode quality and efficiency

| Field | Unit | Meaning | Source |
| --- | --- | --- | --- |
| `decode.raw_m1_ms_per_tok` | ms/token | inverse of raw decode rate | `bench_json.cpp:294` |
| `decode.eff_hbm2_gbs` | GB/s | effective HBM2 read rate (`eff_HBM2` in the log) | same |
| `decode.hbm2_pct_of_ceiling` | % | effective rate as a share of the calibrated ceiling | same |
| `decode.hbm2_ceiling_gbs` | GB/s | calibrated ceiling used for that percentage | `:295` |
| `decode.real_read_gb_per_tok` | GB/token | bytes actually read per decoded token | same |
| `decode.dispatches_per_tok` | dispatches/token | kernel launches per token | `:296` |

### 1.4 Speculative decoding

| Field | Unit | Meaning | Source |
| --- | --- | --- | --- |
| `speculative.<mode>.label` | string | printed label (`MTP K=4`, …) | `bench_json.cpp:281` |
| `speculative.<mode>.tokens` | tokens | tokens generated in that run | same |
| `speculative.<mode>.speedup_vs_raw` | ratio | mode rate / raw rate | same |
| `speculative.<mode>.acceptance_pct` | % | accepted draft tokens | same |
| `kld.dot8_prefill_kld` | nats/token | held-out KL divergence of the dot8 prefill path | `:354` |

### 1.5 Parity, spill, telemetry, ECC

| Field | Unit | Meaning | Source |
| --- | --- | --- | --- |
| `parity.code_vs_tier1.match` / `.total` | tokens | exact greedy matches vs the Tier-1 reference | `bench_json.cpp:301` |
| `parity.code_vs_tier1.verdict` | string | pass/fail wording | same |
| `parity.<mode>_lossless.match` / `.total` | tokens | lossless-mode token comparison | `:283` |
| `first_diff.<mode>` | token index | first differing token, `-1` when identical | `:354` |
| `spill.private_segment_bytes_max` | bytes | largest private segment in the loaded code objects; 0 is the gate | `:355` |
| `telemetry.power_rolling_avg_w` | W | rolling-average package power | `:318` |
| `telemetry.power_avg_limit_w` | W | limit the rolling average is compared against | same |
| `telemetry.power_peak_w` | W | peak package power | same |
| `telemetry.power_mean_w` | W | mean package power over the run | same |
| `telemetry.power_window_s` | s | averaging window | `:319` |
| `telemetry.power_window_kind` / `power_hold` | string | window kind and hold state | `:320` |
| `telemetry.power_avg1s_w` / `power_window1s_s` | W / s | 1-second average and its window | `:318-320` |
| `telemetry.tmem_max_c` | °C | highest memory-junction temperature observed | `:321` |
| `telemetry.verdict` | string | PASS/WARN/FAIL wording from the gate | same |
| `telemetry.cards[]` | one row per DRM card | per-card power and temperature observations, timestamped | `:307-313` |
| `gpus[].id` | `gpuN` | card index in sysfs order, never a bus address | `:326` |
| `gpus[].tmem_c` | °C | last memory temperature | same |
| `gpus[].power_cap_w` | W | power cap | same |
| `ras.<gpuN>.<block>.ue` / `.de` / `.ce` | error counts | uncorrectable / deferred / correctable per RAS block (`umc`, `gfx`, `hdp`, `mmhub`, `pcie_bif`, `sdma`) | `:347` |
| `ras_window` | `absolute` or `delta` | whether counts are absolute or deltas over the run | `:357` |

## 2. HTTP serving metrics — `GET /metrics` (Prometheus text 0.0.4)

Producer: `core/metrics.cpp`, `Registry::exposition`. Types are declared in the
exposition (`# TYPE`), so a scraper sees counter/gauge/histogram directly.

| Metric | Type | Unit | Meaning | Source |
| --- | --- | --- | --- | --- |
| `vegajet_requests_total` | counter | requests | finished generation requests, any outcome | `metrics.cpp:330` |
| `vegajet_requests_failed_total` | counter | requests | generator failures | `:331` |
| `vegajet_requests_cancelled_total` | counter | requests | engine-reported cancellations | `:332` |
| `vegajet_prompt_tokens_total` | counter | tokens | prompt tokens processed | `:333` |
| `vegajet_generated_tokens_total` | counter | tokens | tokens generated | `:334` |
| `vegajet_active_requests` | gauge | requests | requests generating now | `:337` |
| `vegajet_batch_size` | gauge | sequences | sequences in the active decode batch | `:338` |
| `vegajet_queue_depth` | gauge | requests | requests waiting for a slot | `:339` |
| `vegajet_ttft_seconds` | histogram | seconds | time to first token | `:340` |
| `vegajet_tpot_seconds` | histogram | seconds | time per output token after the first | `:341` |
| `vegajet_e2e_seconds` | histogram | seconds | request latency, first byte in to last token out | `:342` |
| `vegajet_prefix_cache_hit_tokens_total` | counter | tokens | prompt tokens served from the prefix cache | `:345` |
| `vegajet_prefix_cache_lookup_tokens_total` | counter | tokens | prompt tokens looked up | `:346` |
| `vegajet_prefix_cache_hit_ratio` | gauge | ratio 0–1 | hit rate over all lookups | `:347` |
| `vegajet_moe_lru_hits_total` / `_misses_total` | counter | lookups | expert LRU hits / misses | `:348-349` |
| `vegajet_moe_lru_hit_ratio` | gauge | ratio 0–1 | expert LRU hit rate | `:350` |
| `vegajet_spec_drafted_tokens_total` | counter | tokens | draft tokens proposed | `:351` |
| `vegajet_spec_accepted_tokens_total` | counter | tokens | draft tokens accepted | `:352` |
| `vegajet_spec_verify_steps_total` | counter | steps | verify steps | `:353` |
| `vegajet_spec_mean_accept` | gauge | tokens/step | accepted draft tokens per verify step | `:354` |
| `vegajet_spec_acceptance_ratio` | gauge | ratio 0–1 | accepted / drafted | `:355` |
| `vegajet_spec_governor_enabled` | gauge | 0/1 | suffix governor active | `:358` |
| `vegajet_spec_governor_k` | gauge | tokens | draft depth of the last governor decision | `:361` |
| `vegajet_http_requests_total` | counter | requests | HTTP requests parsed | `:389` |
| `vegajet_http_completions_total` | counter | requests | completions answered | `:390` |
| `vegajet_http_streamed_total` | counter | requests | completions sent as SSE | `:391` |
| `vegajet_http_cancelled_total` | counter | requests | client went away | `:392` |
| `vegajet_http_rejected_total` | counter | requests | refused with 503 (queue full) | `:393` |
| `vegajet_http_errors_total` | counter | requests | generation failures | `:394` |
| `vegajet_gpu_temperature_celsius` | gauge | °C | labels `card`, `sensor` = edge/junction/mem (TMem) | `:365-370` |
| `vegajet_gpu_power_watts` | gauge | W | label `card` | `:372-374` |
| `vegajet_gpu_ras_errors_total` | counter | errors | labels `card`, `block`, `type` = ue/ce | `:375` |

## 3. Request log — JSONL (one object per line)

Producer: `core/metrics.hpp::RequestRecord` / `JsonlLogger`; written at 0600,
append-only, one write per line so concurrent requests never interleave. No
prompt or completion text is ever logged.

| Field | Unit | Meaning |
| --- | --- | --- |
| `ts` | Unix seconds | request finish time |
| `id` | request id | server-assigned |
| `status` | HTTP status | 200 ok, 499 client gone, 500 generator error |
| `finish` | string | `stop`, `length`, `cancelled`, `error`, `tool_calls` |
| `prompt_tokens` | tokens | prompt length |
| `completion_tokens` | tokens | generated length |
| `ttft_ms` | ms | time to first token |
| `tpot_ms` | ms | time per output token after the first |
| `e2e_ms` | ms | end-to-end latency |
| `cancelled` | bool | request was cancelled |

## 4. Golden capture and comparison (VJ-105)

`tools/golden_capture.py` writes one directory per capture: `perf.json` (the
scorecard above), `parity_code.tokens` (129-token greedy vector),
`logits.vjlg` (full-vocabulary held-out logits, VJLG v1), a sanitized GPU
profile, `doctor.json`, per-step logs, and `manifest.json` with SHA-256 and size
of every artifact, git commit/branch/dirty flag, toolchain versions, host shape,
and the exact argv and duration of each step.

`tools/golden_compare.py` gates: exact token parity (0 tolerance), mean KLD
≤ 0.045 nats and top-1 agreement ≥ 0.99 on the logits, no throughput metric down
more than 2%, spill 0 B, UE 0 / DE 0, TMem < 75 °C (docs/RIG_POLICY.md; was 65 °C before 2026-12-11).

## 5. Auxiliary surfaces

- `vegajet doctor --json` — host/device checks with PASS/WARN/FAIL and a numeric
  `VJ-Exxxx` code (`core/doctor_rules.cpp`); used by golden captures as
  `doctor.json`.
- `vegajet top` — reads the Prometheus exposition back (`parse_exposition`) and
  renders it in the terminal.
- `tools/scorecard.py`, `tools/regression_gate.py`, `tools/bench_compare.py`,
  `tools/bench_diff.py` parse the human `[BENCH ...]` lines for the same numbers
  when a JSON scorecard is not available.

## 6. Follow-up (needs code/CI, not this lane)

- `METRICS_MANIFEST.json`: machine-readable per-file counts (lines, tests,
  kernels) produced by `tools/metrics_manifest.py`.
- README benchmark counts generated from that file instead of hand-edited cells.
- A CI check that the manifest is current.
These were deliberately not hand-written here: fabricating counts in a data file
would be worse than the current state, and the generator plus CI job are code
changes owned by VJ-109/VJ-102's implementation lane.
