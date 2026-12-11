# Technical plan — vj-eval, reference runs, scoring curves, docking API

> Historical snapshot; see [AGENTS.md](../../../AGENTS.md) for current guidance.

Covers **VJ-202** (harness), **VJ-203** (reference runs), **VJ-206**
(`.vjscore` and `q(p)`), and **VJ-221** (OpenAPI, client, C ABI, recipes).

Status is deliberately split into *code-complete on CPU* and *measured on the
rig*. Nothing below claims a rig number that has not been produced.

| Item | Status | Evidence |
|---|---|---|
| VJ-202 harness | **code-complete** | `eval/`, `tools/vj_eval.py`, 19 CPU tests, ctest target `vj_eval_cpu` |
| VJ-202 rig validation | pending | needs a served model and the reference JSON from VJ-203 |
| VJ-203 reference runs | **producer code-complete** (`bench --dump-logits` VJLG v1 read natively by `eval/kld.py`; sampler JSONL dump; OpenAPI states the wire gap) | one capture on the rig: `python3 tools/golden_capture.py --model MODEL --cards 0,1,2` |
| VJ-206 `.vjscore` / `q(p)` | code-complete (driver) | `.vjscore` v1 writer+validator, 3-screen bisection + 1 full run, resume, CPU tests (§5.4); rig curves still need `serve` to honour `VJ_AUTOCUT_P` |
| VJ-221 spec/client/header/recipes | **code-complete** | `docs/api/openapi.yaml`, `clients/python/`, `include/vegajet/c_api.h`, `docs/api/ROUTER_RECIPES.md` |
| VJ-221 router smoke | pending | needs a running 1-card endpoint (three recipes) |

## 1. Goal and constraints

AutoCut promises “≥ 98% of the model’s intelligence” (docs/specs/AUTOCUT.md).
That number is only meaningful if it is measured the same way every time and
against a published reference. The harness therefore has two jobs:

1. **KLD** against a reference logprob dump on a fixed calibration set.
2. **A six-task suite** with deterministic decoding, per-task deltas and
   confidence intervals, plus a 100-item screening mode for bisection.

Both run over HTTP so the same tool can measure VegaJet, llama.cpp or any other
OpenAI-compatible server. The harness itself is GPU-free; the rig only serves
the model.

## 2. Delivered surface

```
eval/__init__.py            client re-export (stdlib only)
eval/tasks.py               six built-in task corpora + graders
eval/suite.py               runner, Wilson CIs, Markdown, compare
eval/kld.py                 top-k/logits KLD, tail bucket, bootstrap CI
eval/vj_eval.py             CLI: kld | suite | compare
eval/__main__.py            python3 -m eval
tools/vj_eval.py            python3 tools/vj_eval.py wrapper
tests/mock_v1_server.py     in-process OpenAI/Anthropic mock
tests/test_vj_eval.py       19 tests: KLD math, grading, screen, compare
tests/test_eval_client.py   11 tests: client, SSE, spec/header/recipe shape
test_eval_api.py             root discovery adapter (plain unittest discover)
cmake/lanes/eval_api.cmake  ctest registration (CPU only)
docs/api/openapi.yaml       OpenAPI 3.1 for the routes that exist
clients/python/             MIT client, urllib only, no dependencies
include/vegajet/c_api.h     DRAFT C ABI (not exported yet)
docs/api/ROUTER_RECIPES.md  LiteLLM, OpenWebUI, Continue
```

## 3. VJ-202 — harness

### 3.1 Endpoint contract

The suite uses `POST /v1/chat/completions` with:

```json
{"model": "vegajet",
 "messages": [{"role": "user", "content": "<item prompt>"}],
 "temperature": 0.0, "seed": 0, "max_tokens": 128}
```

`core/server.cpp` implements `temperature`, `seed`, `max_tokens`, `stop`,
`stream`, `stream_options.include_usage`, `tools`, `tool_choice`,
`parallel_tool_calls` and `reasoning_format`. Unknown fields are ignored. The
client accepts a server root or a URL ending in `/v1`.

Deterministic decoding means greedy (`temperature: 0`) and a fixed seed. The
server does not promise bit-identical greedy output across batches, so the
suite records `temperature`, `seed` and `max_tokens` in every report; rerun
agreement is an acceptance check, not an assumption.

### 3.2 KLD

A dump is JSON, JSONL, or a JSON object with `records`. One record is one token
position:

```json
{"id": "item-07#12",
 "top_logprobs": [{"token": " the", "logprob": -0.12},
                  {"token": " a", "logprob": -2.40}]}
```

Full-vocabulary records are also accepted:

```json
{"id": "item-07#12", "logits": [0.1, -1.2, 0.7], "tokens": [" the", " a", " of"]}
```

`python3 -m eval.vj_eval kld --ref/--cand` also takes the VJLG v1 binary that
`vegajet bench MODEL --dump-logits FILE` writes (see §3.2 "Done in this branch"),
so a rig KLD is a two-file command with no conversion step.

Top-k comparison uses the union of both top-k sets and keeps the remaining
probability mass as one shared tail bucket per side. This is mass-correct and
avoids the usual error of renormalising each truncated distribution to 1, which
silently deletes the tail where pruning damage usually appears. Full logits use
an exact softmax. Values are natural logarithms, like the OpenAI API.

The report has `n_positions`, `mean_kld`, `mean_kld_bits`, `p99_kld`,
`max_kld`, a percentile bootstrap 95% CI for the mean, `top1_agreement`, and
`pass` when `--threshold` is given. AUTOCUT’s gate is mean KLD ≤ 0.02.

**Known dependency:** the current server does not return `logprobs`. VJ-202
ships the comparison engine and the dump format; VJ-203 must produce dumps.
Two acceptable producers, in order of preference:

1. Add `logprobs`/`top_logprobs` to the chat request and response (the sampler
   already computes up to 20 token logprobs in `core/sampler_stack`). This also
   unblocks RL rollout use cases.
2. A debug-only `vegajet score --dump-logits <file>` path that writes the same
   JSONL from the calibration prompts.

Until one lands, `kld` is fully testable on CPU with synthetic dumps, but a rig
KLD number cannot be produced. This is tracked as the first open item.

**Done in this branch.** Option 1 turned out not to be small: the GPU decode path
samples on the device (`models/ornith/ornith_gpu.cpp` argmax reduction over the
vocabulary) and returns one token id, so there is no host-side distribution at
sampling time, and `core/sampler_stack`'s `n_logprobs` is not on that path. Adding
wire `logprobs` would need a device top-k logits kernel plus a `TokenEvent` and
SSE plumbing change, i.e. an oracle edit — so this branch ships the dump side and
records the gap in the API contract instead:

```bash
# A. rig producer (already existed, now a first-class KLD input): full-vocabulary
#    last-position logits of the held-out prompts, VJLG v1 binary
python3 tools/golden_capture.py --model MODEL --cards 0,1,2          # writes logits.vjlg
python3 -m eval.vj_eval kld --ref rig-results/golden/D1/logits.vjlg \
                            --cand rig-results/golden/D2/logits.vjlg --threshold 0.045

# B. debug producer at the host sampler: one JSON object per sampled position
VEGAJET_LOGITS_DUMP=run.jsonl VEGAJET_LOGITS_DUMP_TOPK=20 <the run that samples>
python3 -m eval.vj_eval kld --ref run.jsonl --cand run2.jsonl
```

* `eval/kld.py::load_dump` detects the `VJLG` magic and decodes the binary
  directly (`array('f')`, little-endian, byte-swapped on big-endian hosts): no
  converter, no JSON blow-up for a 248K vocabulary. Size, version and magic are
  validated; a truncated dump raises instead of silently comparing garbage.
* `core/sampler_stack` writes the JSONL when `VEGAJET_LOGITS_DUMP` names a file
  (`VEGAJET_LOGITS_DUMP_TOPK` 1..20, default 20; `VEGAJET_LOGITS_DUMP_ID` prefixes
  the record ids). Records are `{"id","chosen","chosen_logprob","top_logprobs":
  [{"token":"tok:<id>","logprob"}]}`, i.e. the record shape above with stable
  per-vocabulary token keys; the file is appended to, so delete it before a run.
  It is inert without the environment variable.
* `docs/api/openapi.yaml` now says the request fields are accepted and ignored,
  and names both producers (`x-vegajet-logprobs`), so no client can believe the
  wire supports them.
* CPU tests: `tests/test_sampler_logits_dump.cpp` (dump format, top-k bound,
  equality with `n_logprobs`, inert without the env) and
  `tests/test_golden_tools.py::VjlgKldTest` (VJLG reader, KLD identity, rejection
  of bad dumps). Registered by `cmake/lanes/golden.cmake`.

Remaining for a *rig* KLD number: run the capture (A) twice, or once against a
llama.cpp reference that dumps the same held-out prompts.

### 3.3 Suite

| Task | Built-in items | Grader |
|---|---:|---|
| `arithmetic` | 30 | numeric exact |
| `multiple_choice` | 20 | first A–D letter |
| `code_completion` | 15 | whitespace/quote-normalised exact |
| `instruction_following` | 20 | normalised exact |
| `long_context_retrieval` | 10 | hidden access code exact |
| `tool_call_json` | 15 | JSON parse + name/arguments match |
| **total** | **110** | |

The built-ins are generated or fixed in `eval/tasks.py` with seed `20261201`;
there is no download. The production corpus is ~300 items per task with the
same item schema. `--screen 100` is stratified round-robin across tasks, so a
screen always covers all six and is independent of latency. `--tasks` limits a
run; `--build-seed` changes item generation only.

### 3.4 Output and comparison

`suite` writes JSON (`schema: vegajet.eval.v1`) with `overall`, per-task
`score/passed/total/errors/ci95`, decoding config, endpoint/model and every
item result (`id`, `task`, `passed`, truncated `output` or `error`). It also
prints a Markdown table and can write it with `--markdown-out`.

`compare` implements the gate:

* absolute drop ≤ **0.003** (0.3 pt) by default;
* candidate/baseline ratio ≥ **0.98**;
* no single common task drops more than **0.04** (AUTOCUT risk rule).

All three are configurable. Exit code 1 means the gate failed.

### 3.5 CPU tests

```bash
python3 -m unittest discover -s tests -p 'test_vj_eval.py'
python3 -m unittest discover -s tests -p 'test_eval_client.py'
```

```bash
cmake -S . -B build-lane -G Ninja
ctest --test-dir build-lane -R 'vj_eval' --output-on-failure
```

The tests start `tests/mock_v1_server.py` on an ephemeral loopback port. They
cover: identical/shifted KLD against hand-computed values, logits vs top-k
agreement, missing IDs, thresholds, all six graders, screen determinism, full
and filtered modes, request parameters, concurrency vs sequential, compare
pass/fail/relative/per-task gates, client health/models/chat/completions,
SSE parsing, HTTP and transport errors, bearer headers, OpenAPI presence, MIT
headers, C ABI symbols and recipe text.

## 4. VJ-203 — reference runs on the rig

### 4.1 Models and lanes

| Role | Model | Cards | Quant | Window |
|---|---|---|---|---|
| Primary reference | Ornith-122B | 3 | Q8 or BF16 if it fits | night |
| Open MoE A | Qwen3-30B-A3B | 1 | Q8 | day lane |
| Open MoE B | gpt-oss-120b | 1 | Q8, fall back to Q4 | day lane |

All jobs go through `tools/rig_queue.sh`; `/dev/kfd` is single-owner. One card
by default, the whole rig only in the night queue.

### 4.2 Procedure

For each model/quant:

1. Record provenance: git SHA, model file SHA-256, quant, card mask, server
   flags, item count and date in `manifest.json`. Never commit the model.
2. Start the server under the queue:

   ```bash
   tools/rig_queue.sh --cards 0 -- \
     ./build/vegajet serve --model <model>.GGUF --ctx 8192 \
       --host 127.0.0.1 --port 8080 --model-id <name>
   ```

3. Wait for `GET /health` to return `status: ok`, then run the full suite:

   ```bash
   python3 -m eval.vj_eval suite \
     --base-url http://127.0.0.1:8080 --model <name> \
     --json-out rig-results/golden/<name>-<quant>-suite.json \
     --markdown-out rig-results/golden/<name>-<quant>-suite.md
   ```

4. Run the 100-item screen twice and require the two overall scores to agree
   within 0.3 pt (VJ-202 acceptance). Record both in the manifest.
5. Produce the KLD dump for the same prompt/token sequence. The fixed token
   sequence is the reference model’s greedy continuation; the candidate is
   scored on that sequence (teacher forcing), which is the only way the two
   records share IDs and tokens.
6. Stop the server; the queue JSON and ECC delta go into the PR.

Output layout (git-ignored by `rig-results/`):

```
rig-results/golden/
  manifest.json
  <name>-<quant>-suite.json
  <name>-<quant>-suite.md
  <name>-<quant>-screen-a.json
  <name>-<quant>-screen-b.json
  <name>-<quant>-kld-ref.jsonl
  <name>-<quant>-kld-cand.jsonl
```

Curated, weight-free summaries (`suite.json` + `manifest.json`) can be copied
to a small reviewed `docs/reference/` tree once the numbers are accepted; the
dumps stay out of git.

### 4.3 Acceptance

* Two reruns agree within ±0.3 pt overall.
* A full run fits in one night on 3× MI50 (target ≤ 3.2 h).
* The reference JSON is published and consumed by `compare`.
* KLD mean and p99 are recorded; mean KLD ≤ 0.02 for an unpruned reference.

### 4.4 First open item

The logprob dump producer (see 3.2). Without it the suite half of VJ-203 can
run, but the KLD half cannot. Do this before the first reference night.

## 5. VJ-206 — `vegajet score`, `.vjscore`, and `q(p)`

### 5.1 `.vjscore` format

Small JSON (a few KB), inspectable, one file per model/quant. Implemented by
`eval/score.py` (`write_score`/`score_problems`); `tools/vegajet_score.py
validate` is the checker. `--seed-from` carries the expert/traffic statistics
from an earlier producer into a new file, so the C++ `vegajet score` path and
this Python driver write the same document:

```json
{
  "schema": "vegajet.vjscore.v1",
  "model": {"id": "ornith-122b", "sha256": "<file-hash>", "layers": 0, "experts": 0},
  "calib": {"name": "default-mix", "tokens": 2000000, "domains": ["code", "chat", "math"]},
  "hw": {"rig": "mi50x3", "cards": 3},
  "experts": {"activation_freq": [[0.0]], "gate_mass": [[0.0]], "razor": [[0.0]]},
  "traffic_skew": {"cold_fraction": [0.0], "traffic_share": [0.0]},
  "quality_curve": {
    "metric": "suite_score_ratio",
    "threshold": 0.98, "max_kld": 0.02, "p_max": 50.0,
    "chosen_p": 12.5, "chosen_source": "interpolated", "predicted_q": 0.98,
    "status": "complete",
    "points": [
      {"p": 0.0, "mode": "screen", "score": 1.0, "q": 1.0, "q_fit": 1.0,
       "n": 100, "passed": 100, "ci95": [0.963, 1.0], "kld": null,
       "kld_p99": null, "kld_ci95": null, "kld_positions": 0,
       "tasks": {"arithmetic": {"score": 1.0, "passed": 20, "total": 20}},
       "decoding": {"temperature": 0.0, "seed": 0, "max_tokens": 128},
       "generated_at": "2026-11-30T22:40:35+00:00", "seconds": 0.86},
      {"p": 12.5, "mode": "full", "score": 0.981818, "q": 0.981818, "q_fit": 0.98,
       "n": 110, "passed": 108, "ci95": [0.936, 0.995], "kld": 0.006,
       "kld_p99": 0.006, "kld_ci95": [0.006, 0.006], "kld_positions": 1,
       "tasks": {}, "decoding": {}, "generated_at": "2026-11-30T22:40:37+00:00",
       "seconds": 0.58}
    ],
    "fit": {"method": "isotonic-decreasing-pava", "isotonic_applied": false,
            "knots": [[0.0, 1.0], [12.5, 0.98], [25.0, 0.94]]}
  },
  "gate": {"pass": true, "checks": {"q": true, "kld": true}, "q": 0.981818,
           "kld": 0.006, "prediction_error": 0.001818, "task_drops": {}},
  "provenance": {
    "created": "2026-11-30T22:40:34+00:00", "updated": "2026-11-30T22:40:37+00:00",
    "vj_eval_version": "0.1.0", "git": "<sha>", "launcher": "<template>",
    "screen_items": 100,
    "runs": [{"p": 0.0, "mode": "screen", "generated_at": "...", "seconds": 0.86}]
  }
}
```

Rules: `p` is percent of experts pruned; `score` is the raw suite score, `q` is
that score relative to `p = 0`; `q_fit` is the monotone curve evaluated at `p`
(for a full point this is the prediction the curve made); `ci95` is the Wilson
interval; `n` is the item count (`100` screen / `110` full for the built-in
corpus, overridden by `--screen-items` for the screen). `kld*` is present only
when `--kld-ref`/`--kld-cmd` are supplied. A point's `mode` is `screen` or
`full`, and `(p, mode)` is unique; a complete curve has exactly three screen
points and one full point. `validate` rejects an out-of-order point, a
non-monotone `q_fit`/`knots`, a duplicated `(p, mode)`, a timestamp that does
not parse, or a `complete` claim without 3+1 points. The planner reads
`quality_curve`, `traffic_skew` and the expert statistics; everything else is
provenance.

### 5.2 `q(p)` by bisection — 3 screens + 1 full

A 7-point sweep is 11.2 h on the primary model; the sprint budget is 3.2 h.
The driver (`eval/score.py`, `CurveDriver`) measures exactly four points:

1. **Screen A** at `p = 0` (baseline for the ratio; `q(0) = 1` by construction).
2. **Screen B** at `p_max / 2` (default `p_max = 50`, so `p = 25`).
3. **Screen C** at the midpoint of the half interval that contains the budget:
   `(p_max/2, p_max)` if the midpoint still passes, else `(0, p_max/2)`.

Each screen is `--screen-items` items (100), stratified, temperature 0. The
three points are fitted with a monotone piecewise-linear `q(p)`; a measured
rise with `p` is noise, so a pool-adjacent-violators (isotonic) pass flattens
the offending neighbours before interpolation. Solve `q(p*) = threshold`:

```
p* = p_lo + (threshold - q_lo) * (p_hi - p_lo) / (q_hi - q_lo)
```

Clamped to the tested interval: `clamped_top` returns the last screened `p`
when the budget is never crossed, `clamped_zero` returns 0 when even the
unpruned screen is below budget. Then run **one full suite** at `p*` to confirm
the curve and record KLD. Three screens cost minutes; the full run is the
3.2 h item.

Quality gate for a plan: `q(p*) >= 0.98` **and** mean KLD ≤ 0.02. The 4 pt
per-task rule is recorded in `gate.task_drops` (full run versus the `p = 0`
screen) as information only: a 10-item task there is quantised at 10 pt, so it
is enforced by `vj_eval compare` against a real full baseline, not by the
screen.

Resume: every point is written atomically as soon as it finishes. Re-running the
same command reads the points already in the file, recomputes the schedule from
their measured `q`, and measures only the missing ones — which is what makes a
queue timeout harmless. `--max-runs N` stops deliberately after N new points
and exits 3.

### 5.3 Commands and integration

The Python driver that produces the file today:

```bash
python3 tools/vegajet_score.py curve \
  --launcher "./build/vegajet serve --model model.GGUF --ctx 8192 --port {port}" \
  --model ornith-122b --rig mi50x3 --cards 3 \
  --p-max 50 --min-q 0.98 --max-kld 0.02 \
  --out rig-results/ornith-122b.vjscore

python3 tools/vegajet_score.py validate rig-results/ornith-122b.vjscore
python3 tools/vegajet_score.py show rig-results/ornith-122b.vjscore
```

`{p}` and `{port}` are substituted in `--launcher`; the child also receives
`VJ_AUTOCUT_P`, `VJ_EVAL_PORT`, `VJ_EVAL_BASE_URL`, `VJ_EVAL_MODE` and
`VJ_EVAL_SCREEN_ITEMS`, so a server that reads the prune fraction from the
environment or from a flag both work. Exit codes: 0 gate passed, 1 gate
failed, 2 error, 3 stopped early and resumable. `--kld-ref` plus `--kld-cmd`
(invoked once per point with `{p}`, `{port}` and `{out}`) add the KLD budget.

The C++ `vegajet score <model>.GGUF --calib mix.jsonl --screens 0,25,12.5
--screen-items 100 --out <model>.vjscore` is the eventual port of the same
procedure; it must write this document, not a new one. Until it exists the
Python driver produces the file, and `--seed-from` merges the router/traffic
statistics a C++ producer already wrote.

Acceptance: measured curves for two models; `vegajet score` output is
deterministic for the same inputs; AutoCut predicts within 0.5 pt of the
measured full run.

### 5.4 Done in branch `p/vj206` (CPU; rig work listed, not run)

- `eval/score.py` — `.vjscore` writer/validator (`vegajet.vjscore.v1`),
  monotone `q(p)` fit with the isotonic fix, threshold solve,
  `plan_screens`, `CurveDriver` (launch → wait `/health` → screen/full suite →
  optional KLD → atomic write → resume), gate evaluation.
- `tools/vegajet_score.py` — `curve` / `validate` / `show`, exit codes 0/1/2/3.
- `tests/test_vj_score.py` — 22 CPU tests: isotope/noise, interpolation and
  clamping, both bisection halves, schema rejection, and end-to-end driver runs
  against a subprocess mock whose quality is an injected function of `p`
  (`VJ_MOCK_Q_BASE`/`VJ_MOCK_Q_LINEAR`/`VJ_MOCK_Q_QUAD`). The quadratic case
  `q(p) = 1 - 0.001p - 0.00005p²` crosses 0.98 at `p = 12.36`; the driver
  screens `0 / 25 / 12.5`, chooses `12.5` (error 0.14 pt) with exactly 3
  screens + 1 full run, and the resumed half-run measures no point twice.
  `cmake/lanes/vj206.cmake` registers the ctest target `vj_score_cpu`.
- `ops/rig_jobs/VJ-206.sh` — the Ornith and 1-card 30B-A3B / gpt-oss job lines
  with pass criteria.

Exact next step: wire `serve` to honour `VJ_AUTOCUT_P` (AutoCut load-time
pruning) so the launcher in the rig jobs actually changes the model, then run
`ops/rig_jobs/VJ-206.sh`; the curves are the last input the planner needs.

## 6. VJ-221 — docking surface

### 6.1 OpenAPI 3.1

`docs/api/openapi.yaml` documents exactly what `core/server.cpp` serves:
`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/messages`, `/metrics`.
It includes the real request fields, finish reasons, usage/timings, SSE chunk
shape and the two error envelopes. It explicitly does **not** invent
`/v1/completions` or `/v1/embeddings`; those remain roadmap items.

Validation is optional in CPU CI because PyYAML is not a repository
dependency. `tests/test_eval_client.py` always checks structure and, when
PyYAML is importable, parses the document. A full validator
(`openapi-spec-validator` or Redocly) can run in the docs job without changing
the runtime dependency set.

### 6.2 MIT Python client

`clients/python/vegajet_client/` uses `urllib` only and carries
`SPDX-License-Identifier: MIT` plus an MIT `LICENSE`. It exposes `health()`,
`models()`, `metrics()`, `chat()`, `chat_text()`, `stream_chat()`,
`stream_text()` and `completions()` (a documented text-completion shim over the
chat route). HTTP errors surface as `VegaJetError` with status and body.

### 6.3 C ABI draft

`include/vegajet/c_api.h` is clearly marked **DRAFT, NOT FROZEN**: opaque
`vj_handle`, sized structs, `vj_open/plan/load/generate/kv_*/close`, a token
callback, stable error enum and an ownership rule for returned strings. No
symbol is exported from the current tree; the network API is the stable
boundary until the `sdk-v1` tag.

### 6.4 Router recipes

`docs/api/ROUTER_RECIPES.md` documents the docking surface and
`docs/api/recipes/` carries the copy-paste files: `litellm.config.yaml`,
`openwebui.env` + `openwebui.compose.yaml`, `continue.config.yaml` +
`continue.config.json`, `aider.env`, `openai_sdk.py`, `anthropic_sdk.py` and
`curl.sh`. CPU CI (`tests/python/test_router_recipes.py`, ctest
`router_recipes_cpu`) parses every config, asserts base URL, route and model id
against `docs/api/openapi.yaml` and the `clients/python` defaults, and replays
the five curl bodies against `tests/mock_v1_server.py` (chat, SSE with usage,
`/v1/messages`). The OpenAI/Anthropic SDK scripts execute against the mock
when those packages are installed (skipped with a message otherwise); the YAML
parse is skipped only when PyYAML is absent, matching §6.1. That is shape
coverage, not model quality.

End-to-end smoke through LiteLLM against a real model is the optional rig job
`ops/rig_jobs/VJ-221.sh` (1 card; starts `vegajet serve`, a LiteLLM proxy on
:4000, then the curl and SDK recipes; pass criterion in the file header). It is
not claimed as measured here.

Done in branch: recipes split into standalone files, request replay + SDK smoke
in CPU CI, rig job added. Exact next step: run `ops/rig_jobs/VJ-221.sh` on the
rig and attach the log to VJ-221; an OpenWebUI/Continue UI smoke still needs a
human session.

## 7. Fastest integration order

1. **Day 1 (CPU):** merge the harness, client, spec and tests. No rig wait.
2. **Day 1–2 (CPU):** add the logprob capture path (response fields or debug
   dump) behind a flag with a unit test on a recorded token sequence.
3. **Night 3–4 (rig):** reference suite + KLD dumps for Ornith-122B; publish
   the JSON. Day lanes run Qwen3-30B-A3B and gpt-oss-120b.
4. **Day 5 (CPU):** wire `compare` into the AutoCut/CI gate; add the `.vjscore`
   writer and the bisection driver.
5. **Nights 4–6 (rig):** 3 screens + 1 full per model; fill `quality_curve`.
6. **Day 9 (rig):** LiteLLM/OpenWebUI/Continue smoke on a 1-card endpoint;
   attach logs to VJ-221.
7. **Day 10:** v0.2.0 gate uses the published reference and the measured
   curves.

## 8. CPU vs rig

| Check | CPU | Rig |
|---|---|---|
| KLD math, dump parsing, CI | yes | — |
| Suite grading, screening, compare | yes (mock) | — |
| OpenAPI/client/SSE shape | yes (mock) | — |
| Real sampling determinism | — | yes |
| Reference suite + KLD dumps | — | yes |
| Long-context memory and tok/s | — | yes |
| Router recipes end-to-end | config shape only | yes |

## 9. Iteration loop

1. Change code.
2. `python3 -m unittest discover -s tests -p 'test_vj_eval.py'` and
   `... -p 'test_eval_client.py'`.
3. Configure once (`cmake -S . -B build-lane -G Ninja`) and run
   `ctest --test-dir build-lane -R vj_eval --output-on-failure`.
4. Against a live endpoint: `vj_eval suite --screen 100 --json-out run.json`;
   inspect failing item IDs, then `vj_eval compare` against the golden JSON.
5. For quality work: `vj_eval kld --ref golden.jsonl --cand run.jsonl
   --threshold 0.02`.
6. Attach the queue JSON and the run JSON to the PR; update the manifest.

## 10. Open items

- [ ] Logprob capture path (blocks rig KLD; first VJ-203 task).
- [ ] Reference suite runs for the three models; publish JSON.
- [ ] `vegajet score` C++ entry point and `.vjscore` writer.
- [ ] Bisection driver against the 100-item screen.
- [ ] End-to-end router smoke on a 1-card endpoint.
- [ ] Full OpenAPI validation in the docs CI job (optional validator).
