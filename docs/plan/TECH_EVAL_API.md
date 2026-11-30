# Technical plan — vj-eval, reference runs, scoring curves, docking API

Covers **VJ-202** (harness), **VJ-203** (reference runs), **VJ-206**
(`.vjscore` and `q(p)`), and **VJ-221** (OpenAPI, client, C ABI, recipes).

Status is deliberately split into *code-complete on CPU* and *measured on the
rig*. Nothing below claims a rig number that has not been produced.

| Item | Status | Evidence |
|---|---|---|
| VJ-202 harness | **code-complete** | `eval/`, `tools/vj_eval.py`, 19 CPU tests, ctest target `vj_eval_cpu` |
| VJ-202 rig validation | pending | needs a served model and the reference JSON from VJ-203 |
| VJ-203 reference runs | **producer code-complete** (`bench --dump-logits` VJLG v1 read natively by `eval/kld.py`; sampler JSONL dump; OpenAPI states the wire gap) | one capture on the rig: `python3 tools/golden_capture.py --model MODEL --cards 0,1,2` |
| VJ-206 `.vjscore` / `q(p)` | pending | format fixed here; producer needs VJ-203 + a scoring entry point |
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

Small JSON (KBs), inspectable, one file per model/quant. Proposed schema:

```json
{
  "schema": "vegajet.vjscore.v1",
  "model": {"id": "ornith-122b", "sha256": "<file-hash>", "layers": 0, "experts": 0},
  "calib": {"name": "default-mix", "tokens": 2000000, "domains": ["code", "chat", "math"]},
  "experts": {
    "activation_freq": [[0.0]],
    "gate_mass": [[0.0]],
    "razor": [[0.0]]
  },
  "traffic_skew": {"cold_fraction": [0.0], "traffic_share": [0.0]},
  "quality_curve": {
    "metric": "suite_score_ratio",
    "points": [
      {"p": 0,  "q": 1.0,  "ci95": [1.0, 1.0],
       "mode": "full", "items": 0, "kld_mean": 0.0},
      {"p": 15, "q": 0.0,  "ci95": [0.0, 0.0],
       "mode": "screen", "items": 100}
    ]
  },
  "provenance": {
    "created": "YYYY-MM-DD",
    "git": "<sha>",
    "rig": "3x MI50",
    "commands": ["python3 -m eval.vj_eval suite --screen 100"]
  }
}
```

Rules: `p` is percent of experts pruned; `q` is the suite score relative to
`p = 0`; `ci95` comes from the Wilson interval; `kld_mean` is present on full
points. The planner reads only `quality_curve`, `traffic_skew` and the expert
statistics; everything else is provenance.

### 5.2 `q(p)` by bisection — 3 screens + 1 full

A 7-point sweep is 11.2 h on the primary model; the sprint budget is 3.2 h.
Use:

1. **Screen A** at `p = 0` (sanity; must be 1.0 relative to itself).
2. **Screen B** at `p = 15`.
3. **Screen C** at `p = 35`.

Each screen is 100 items, stratified, temperature 0. Fit a monotone piecewise
linear `q(p)` through the three points (a fourth point at `p = 50` replaces
one screen if both 15 and 35 are still above 0.98). Solve `q(p*) = 0.98`:

```
p* = p_lo + (0.98 - q_lo) * (p_hi - p_lo) / (q_hi - q_lo)
```

Clamp to the tested interval. Then run **one full suite** at `p*` to confirm
the curve and record KLD. Three screens cost minutes; the full run is the
3.2 h item. This is exactly the roadmap rule “3 screening runs (100 items) + 1
full run per model”.

Quality gate for a plan: `q(p*) >= 0.98` **and** mean KLD ≤ 0.02 **and** no
task drops more than 4 pt versus `p = 0`.

### 5.3 Commands and integration

Planned producer:

```bash
./build/vegajet score <model>.GGUF --calib mix.jsonl \
  --screens 0,15,35 --screen-items 100 --out <model>.vjscore
```

The C++ command is not in this lane. Until it exists, drive the same procedure
from Python: run `vj_eval suite --screen 100` at each `p`, then one full run,
and assemble the `.vjscore` with a small writer. The planner (`q(p)`) and
`vj_eval compare` share the ratios, so the curve is reproducible before the
C++ port.

Acceptance: measured curves for two models; `vegajet score` output is
deterministic for the same inputs; AutoCut predicts within 0.5 pt of the
measured full run.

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
