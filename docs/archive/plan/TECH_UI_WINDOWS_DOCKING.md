# Tech plan — Embedded web UI (VJ-215), Windows client (VJ-216), Phase B gate (VJ-222)

> Historical snapshot; see [AGENTS.md](../../../AGENTS.md) for current guidance.

**Status:** first UI slice implemented and **served by the binary** (`GET /`, `GET /ui/*`, VJ-215 step 2, branch
`w3/uiserve`); **step 3 on `p/vj215-api`** serves the page data as JSON (`GET /vj/v1/rig`, `/vj/v1/plan`,
`/vj/v1/logs`); **step 4 on `p/vj215c`** adds `GET /vj/v1/advisor` (the reference catalog ranked by the CPU
planner, with explanations), `POST /vj/v1/plan` (a validated `{"cards","context","tp"}` body), drops the wildcard
CORS for an exact allow-list, and gives the Advisor pane its table; the Windows client is **built** (VJ-216,
branch `p/vj216`, §2.7); the VJ-214 signed catalog, download jobs and `goal`/`kv_bits` sliders are still open.
**Scope:** VJ-215, VJ-216, VJ-222. VJ-203 (reference eval runs) is owned elsewhere and is not covered.
**Inputs:** `docs/specs/UI_AND_WINDOWS.md`, `docs/specs/DOCKING_SDK.md`,
`docs/archive/briefs/B6_B7_B9_advisor_ui_docking.md`, `docs/archive/masterplan/03_ROADMAP_v3_SPRINT.md`,
`backlog/ISSUES_v3_SPRINT.csv`, and the current server in `core/server.cpp` / `core/server.hpp`.

---

## 0. What the server does today

`vegajet serve` is a zero-dependency HTTP/1.1 server. The routes below are the whole public surface; anything the
UI shows must be derived from them or from a route added in this plan.

| Route | Method | Source | Response |
|---|---|---|---|
| `/health` | GET | `core/server.cpp:500-520` | JSON `{status, model, in_flight, max_queue}` |
| `/v1/models` | GET | same branch | OpenAI list with one entry: `id`, `object`, `created`, `owned_by`, `context_length` when non-zero |
| `/v1/chat/completions` | POST | `core/server.cpp:522` | JSON completion, or `text/event-stream` when `"stream": true` |
| `/v1/messages` | POST | same branch | Anthropic-compatible request/response through `core/anthropic_shim` |
| `/metrics` | GET | `core/server.cpp:489-498` | Prometheus text when `ServerOptions::metrics_text` is set (`vegajet serve` always sets it; `--metrics-hw` adds GPU telemetry) |
| any other path | — | end of dispatch | 404 JSON error |

Other facts that matter for the UI:

- Default bind is `127.0.0.1:8080` (`core/server.hpp:69-70`). `--host` exists but there is **no API-key check
  yet**; that is VJ-108. Treat "key required off loopback" as a hard prerequisite, not as something the UI invents.
- Every response carries `Access-Control-Allow-Origin: *` (`core/server.cpp:225`), and `OPTIONS` returns 204 with
  `Allow-Methods: GET, POST, OPTIONS` (`core/server.cpp:482-487`). This makes a UI on another origin (or opened
  from disk) able to call the API today. It also means any web page can call a keyless loopback node.
- SSE chunks are OpenAI-shaped: `choices[0].delta.content`, `delta.reasoning_content`, `delta.tool_calls`, a final
  `choices[0].finish_reason`, an optional usage-only chunk when `stream_options.include_usage` is true, then
  `data: [DONE]` (`core/server.cpp:723-870`).
- The request log is a JSONL file (`--request-log`), not an HTTP route. `vegajet doctor --json` exists but is not
  served either.
- The server has no gzip, no TLS and no static-file handler. The web UI is compiled in as byte arrays and served
  from an exact-match table (§1.2), so no request path is ever opened or joined.

**Consequence:** the UI is possible today for Rig (health/models/metrics), Chat, API examples, and a raw metrics
Logs page. Advisor selection/download and the Plan memory split need new JSON routes owned by the advisor and
planner backends.

---

## 1. VJ-215 — embedded web UI

### 1.1 Acceptance, decomposed

Issue acceptance: **"end-to-end without CLI"** (a fresh user picks, downloads and chats with a model from the UI
only). Split it so progress is measurable:

| ID | Criterion | Depends on |
|---|---|---|
| A1 | `vegajet serve` serves the UI at `/` with no extra process, no npm, no CDN | this plan §1.2 |
| A2 | Rig shows model, queue, engine counters; with hardware metrics, per-card temp/power/ECC | `/health`, `/v1/models`, `/metrics` |
| A3 | Chat streams tokens, shows tool calls and usage, can stop mid-generation | `/v1/chat/completions` |
| A4 | API page shows base URL, model and copy-paste curl/SDK snippets | `/v1/models` |
| A5 | Logs shows recent structured events and doctor warnings without reading files | new `/vj/v1/logs`, `/vj/v1/doctor` |
| A6 | Advisor filters the catalog by goal and starts download+pack+serve with one action | VJ-214 + new advisor routes |
| A7 | Plan draws the per-card split and re-plans on a quality/speed slider | VJ-200/VJ-201 + new plan route |
| A8 | Keyboard-only operation, visible focus, light/dark from `prefers-color-scheme`, readable contrast | static UI |
| A9 | No external network requests from the page; works on a LAN with no internet | static UI + CSP |

A1, A8, A9 are delivered by the static slice in this branch except for the server route (A1). A2/A3/A4 work
against the current server. A5-A7 remain gated on backend routes.

### 1.2 Serving the UI from the binary

**Route map (exact match only; no filesystem path is ever joined from the request):**

| Path | Asset | Content-Type | Notes |
|---|---|---|---|
| `/` | `ui/index.html` | `text/html; charset=utf-8` | app shell |
| `/app.js` | `ui/app.js` | `text/javascript; charset=utf-8` | no modules, classic script |
| `/style.css` | `ui/style.css` | `text/css; charset=utf-8` | |
| `/favicon.ico` | none | — | 204, avoids a 404 in every browser tab |

The relative asset URLs in `index.html` are `style.css` and `app.js`; served at `/` they resolve to `/style.css`
and `/app.js`, so the table above matches the files with no HTML change.

**Landed files**

1. `ui/index.html`, `ui/app.js`, `ui/style.css` — the assets (unchanged by the serving work; plain files, no
   build step of their own).
2. `cmake/lanes/ui_embed.cmake` (new) — lane wiring: a build-time custom command generates
   `${CMAKE_BINARY_DIR}/generated/ui_assets.hpp`, lists it as a source of `vegajet_core` (that is the build edge
   into `core/server.cpp`), and registers the route test `test_server_ui`.
3. `cmake/generate_ui_assets.cmake` (new) — the `cmake -P` generator: `file(READ ... HEX)` per asset, emitted as
   `inline constexpr unsigned char kN[]` byte arrays, the `Asset kAssets[]` table and `kEtag`.
4. `core/server.cpp` — includes the generated header and serves assets from an exact-match table **before** the
   API-key check, with a header-only 304 branch.
5. `core/server.hpp` — no new option; the asset table is compile-time.
6. `tests/test_server_ui.cpp` (new, ctest `test_server_ui`) — loopback route test, CPU only, no model.

**Embedding method.** Byte arrays from `file(READ ... HEX)`, not `configure_file` raw strings. No delimiter can
collide with an asset, the emitted bytes are exactly the file bytes, the encoding of the asset never matters, and
the header is only rewritten when its content changes (an unrelated edit does not rebuild `server.cpp`). The
generator uses nothing but CMake: no `xxd`, no Python, no new build dependency. The earlier raw-string variant is
dropped, so the "asset trips the delimiter" risk in §7 is gone rather than mitigated.

Generated header (shape, abridged):

```cpp
// ${CMAKE_BINARY_DIR}/generated/ui_assets.hpp  — generated, do not edit
namespace vegajet::ui {

struct Asset {
    const char* path;                // exact request path, no globs
    const char* ctype;
    const unsigned char* data;
    std::size_t size;
};

inline constexpr unsigned char kIndexHtml[] = { 0x3c, 0x21, 0x44, /* ... */ };
inline constexpr unsigned char kAppJs[]     = { 0x2f, 0x2a, 0x20, /* ... */ };
inline constexpr unsigned char kStyleCss[]  = { 0x2f, 0x2a, 0x20, /* ... */ };
inline constexpr char kEtag[] = "ui-<short sha>";

inline constexpr Asset kAssets[] = {
    {"/",               "text/html; charset=utf-8",        kIndexHtml, sizeof(kIndexHtml)},
    {"/index.html",     "text/html; charset=utf-8",        kIndexHtml, sizeof(kIndexHtml)},
    {"/ui/",            "text/html; charset=utf-8",        kIndexHtml, sizeof(kIndexHtml)},
    {"/ui/index.html",  "text/html; charset=utf-8",        kIndexHtml, sizeof(kIndexHtml)},
    {"/app.js",         "text/javascript; charset=utf-8",  kAppJs,     sizeof(kAppJs)},
    {"/ui/app.js",      "text/javascript; charset=utf-8",  kAppJs,     sizeof(kAppJs)},
    {"/style.css",      "text/css; charset=utf-8",         kStyleCss,  sizeof(kStyleCss)},
    {"/ui/style.css",   "text/css; charset=utf-8",         kStyleCss,  sizeof(kStyleCss)},
};

}  // namespace vegajet::ui
```

The `#include` is `"ui_assets.hpp"`; `${CMAKE_BINARY_DIR}/generated` is already a private include directory of
`vegajet_core`, so no target change is needed. The alias rows exist because the task's contract is `GET /` and
`GET /ui/*` while `index.html` loads the relative `style.css` / `app.js`, which resolves to the root paths.

**Server dispatch.** `OpenAiServer::Impl::route`, immediately after the path is split off the target and before
the API-key block:

```cpp
if (path == "/" || path.rfind("/ui/", 0) == 0 || path == "/ui" || path == "/app.js" ||
    path == "/style.css" || path == "/index.html") {
    if (req.method != "GET" && req.method != "HEAD") { 405 Allow: GET, HEAD }
    for (const auto& asset : ui::kAssets) {
        if (path != asset.path) continue;
        // If-None-Match == ETag -> 304 with no Content-Length and no body
        // else 200 with Cache-Control: no-cache, ETag, X-Content-Type-Options: nosniff,
        //      Referrer-Policy: no-referrer and the CSP below; HEAD keeps the length, drops the bytes
    }
    respond(fd, error_response(404, "not found", ka), ka);  // unknown /ui/* path
}
```

CSP actually sent (stricter than the first draft: `default-src 'none'`, no `'self'` fallback for anything not
listed, plus `object-src`, `form-action`):

```
default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self';
font-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'
```

`/favicon.ico` answers 204 for GET/HEAD. A 304 is written as a literal status line, never through
`http_response` (which always emits `Content-Length`).

**Cache policy.** All three files are embedded, so the rollout unit is the binary. `Cache-Control: no-cache` plus
a strong `ETag` derived from the git revision gives correct revalidation with one 304 per asset after the first
load and avoids the stale-asset trap that hashed filenames solve in a bundler setup. Do **not** use
`max-age=31536000, immutable` unless the asset URLs are content-hashed; they are not.
No compression: the payload is roughly 40 KB uncompressed, and adding zlib would break the zero-dependency rule.

**Security model**

- **Bind:** loopback by default. A non-loopback bind must require an API key; until VJ-108 lands, reject
  `--host` values that are not loopback in `serve_cmd` option finalization (exit 2 with a clear message). This is
  a prerequisite for shipping the UI, not a UI feature.
- **Static assets are public by design.** They contain no data and no secrets; gating them behind a bearer token
  would break browser navigation (a URL bar cannot send `Authorization`). Gate the data routes, not the code.
  If a deployment wants the UI itself hidden, it binds loopback or puts it behind a reverse proxy with auth.
  **Implemented that way:** the asset branch runs before the API-key check, and `/health`, `/v1/models`,
  `/v1/chat/completions`, `/v1/messages` and `/metrics` stay exactly as gated as before. `test_server_ui` pins
  both halves (assets 200 without a key, `/health` 401 without one and 200 with it).
- **Data routes:** same key as the API. When the key field is non-empty the UI adds an `Authorization` header
  whose value is the word `Bearer`, one space, and the session key. The key lives in `sessionStorage` only, never
  `localStorage`, never a query string (query strings leak through `Referer`, history, and proxy logs), never a
  cookie (cookies plus an allow-listed cross-origin UI would create CSRF exposure — the reason the key never
  travels in a cookie either).
- **CORS — decided and implemented in step 4 (`p/vj215c`).** The unconditional `Access-Control-Allow-Origin: *`
  is gone from `http_response` and from the SSE head. The embedded UI is same-origin and needs no CORS, so the
  default is *no header at all*. A deployment that hosts the UI elsewhere lists exact origins:
  `--cors-origin ORIGIN` (repeatable) > `VEGAJET_CORS_ORIGINS` (comma-separated) > the `cors_origins` config key,
  one list wins as a whole, first layer that names one. Only a listed `Origin` gets the header (plus `Vary: Origin`);
  `OPTIONS` is answered before the API-key check because a preflight carries no credentials, and it returns 204
  with no CORS headers for an unlisted origin. Invalid entries (wildcard, path, non-http scheme) are exit 2 at
  startup, so a typo cannot silently widen the policy.
- **CSP:** `script-src 'self'`, no inline script or style, no `eval`, no external CDN. The page therefore works on
  an air-gapped LAN and cannot exfiltrate through a third-party script.
- **XSS:** every server-derived string is inserted with `textContent`/`createTextNode`; the page contains no
  `innerHTML`, `insertAdjacentHTML` or `document.write`. Model ids, log lines and error bodies are untrusted
  input. The no-`innerHTML` rule is enforced by review; the static test rejects inline handlers, which removes
  the easiest injection sink.
- **Path traversal / directory listing:** only exact matches in a compile-time table; there is no `open()` on a
  request path. Adding a file to `ui/` without regenerating the binary produces a 404, not a read.
- **DNS rebinding:** when the bind is loopback this is moot (a remote origin cannot reach 127.0.0.1 through the
  browser's DNS). For non-loopback binds, validate `Host` against the configured listen address and an optional
  `--public-host` allow-list before serving the UI or the API.
- **TLS:** not in scope for the embedded server. A LAN deployment is plain HTTP; a WAN deployment is a reverse
  proxy with TLS. Say so in the UI footer and in the release notes. The Windows client inherits the same rule.

### 1.3 Page-by-page data sources

**Rig**

| Field | Route | JSON field / metric |
|---|---|---|
| Node alive, model name, in-flight, queue limit | `GET /health` | `status`, `model`, `in_flight`, `max_queue` |
| Model id, context length, owner | `GET /v1/models` | `data[0].id`, `.context_length`, `.owned_by` |
| Requests, failures, cancellations | `GET /metrics` | `vegajet_requests_total`, `vegajet_requests_failed_total`, `vegajet_requests_cancelled_total` |
| Token counters | `GET /metrics` | `vegajet_prompt_tokens_total`, `vegajet_generated_tokens_total` |
| Live concurrency | `GET /metrics` | `vegajet_active_requests`, `vegajet_queue_depth`, `vegajet_batch_size` |
| Latency | `GET /metrics` | `vegajet_ttft_seconds_{sum,count}`, `vegajet_tpot_seconds_{sum,count}` (average in the UI) |
| Cache/spec efficiency | `GET /metrics` | `vegajet_prefix_cache_hit_ratio`, `vegajet_moe_lru_hit_ratio`, `vegajet_spec_acceptance_ratio`, `vegajet_spec_mean_accept` |
| Per-card temperature | `GET /metrics` with `--metrics-hw` | `vegajet_gpu_temperature_celsius{card,sensor}` (`edge`, `junction`, `mem`) |
| Per-card power | same | `vegajet_gpu_power_watts{card}` |
| ECC | same | `vegajet_gpu_ras_errors_total{card,type}` (`ue`, `ce`) |

Prometheus text is a stable scrape format but not a UI contract: label sets can change and histograms need
assembly. The first version parses the names above defensively (a missing family renders `—`). The durable fix is
`GET /vj/v1/rig` (see §1.4) returning one JSON object; the UI then drops the parser. Keep the parser until that
route exists so the Rig page does not depend on a backend lane.

**Advisor**

- Current server: only `GET /v1/models` (the model already loaded). The page must say so instead of inventing a
  catalog; this branch does exactly that.
- Target: `vegajet fit --goal ... --json` (VJ-214) projected over `GET /vj/v1/advisor`. The UI needs
  `id, family, quant, file_size_bytes, min_cards, predicted_tok_s, score, source, source_date, measured`.
- Download/pack progress: `POST /vj/v1/advisor/jobs`, then `GET /vj/v1/advisor/jobs/{id}`. The UI shows a
  progress row per job, refreshes every 2 s, and never blocks the page.
- Scores must carry source + date + measured/estimated, per the advisor spec; the UI renders the badge rather
  than hiding provenance.

**Plan**

- Current server: nothing. The page shows model/context and states that `vegajet plan` in the CLI is
  authoritative.
- Target: `POST /vj/v1/plan` with `{model, tp, ctx, kv_bits, goal}` returning
  `{cards: [{index, weights_bytes, kv_bytes, workspace_bytes, host_offload_bytes}], tok_s, warnings}`.
  The slider debounces 150 ms and re-posts; a response that arrives after a newer request is discarded by
  sequence number.
- The chart is a stacked bar per card (weights / KV / workspace / offload). No chart library: CSS grid with
  percentage widths, plus a table for exact bytes (the table is the accessible source of truth).

**Chat**

- `POST /v1/chat/completions`, body `{model, messages, stream: true, max_tokens, temperature?, tools?,
  stream_options: {include_usage: true}}`.
- Stream: append `choices[0].delta.content`; put `reasoning_content` in a collapsible block; accumulate
  `delta.tool_calls[i].function.{name,arguments}` and show them in a `<details>` viewer; read the usage-only chunk
  for `prompt_tokens`/`completion_tokens`; stop on `[DONE]`.
- Stop button aborts the fetch (`AbortController`); the server already cancels generation on disconnect.
- Errors: show status and the JSON `error.message`; keep the user message in the transcript so retry is cheap.
- Multi-turn history is client-side; no server session. That matches the server's stateless request model.

**API**

- Base URL, model and context from `/health` + `/v1/models`; snippets are generated in the browser from those
  values, so a copied command always matches the node the page is pointing at.
- Snippets: chat completion, streaming, health/models/metrics, Anthropic messages, OpenAI Python SDK.
- The key is never embedded in a snippet automatically; the snippet says `YOUR_KEY` so a screenshot or a shared
  page does not leak it.

**Logs**

- Current server: raw `/metrics` text. Useful counters, not request events.
- Target: `GET /vj/v1/logs?since=<seq>&limit=200` -> `{next, entries: [{ts, level, event, request_id, status,
  ttft_ms, tpot_ms, prompt_tokens, completion_tokens}]}`. Never include prompt or reply text (the existing JSONL
  logger already omits it; keep that invariant).
- Doctor: `GET /vj/v1/doctor` returns the same JSON as `vegajet doctor --json` (VJ-213). The UI renders warnings
  as a list with a copy button.
- Retention: server keeps a bounded ring (for example 2000 entries) in memory; the JSONL file remains the durable
  record. The UI must not promise history the server does not have.

### 1.4 New routes (contracts the UI codes against)

All under `/vj/v1/` so the OpenAI-compatible surface stays untouched (Docking SDK §"Network API"). These are
owned by the backend lanes; the UI can land first with the "unavailable" states already implemented.

```jsonc
// GET /vj/v1/rig
{"model":"...","cards":[{"index":0,"name":"...","isa":"gfx906","vram_total_bytes":34359738368,
  "vram_used_bytes":0,"temp_c":41,"power_w":143.5,"ecc":{"ue":0,"ce":2}}]}

// GET /vj/v1/advisor?goal=coding&limit=20
// Step 4 (p/vj215c): the reference catalog ranked by the CPU planner — no signed catalog, so no provenance claim.
{"source":"planner/catalog.cpp reference list ranked by the CPU planner; not the VJ-214 signed catalog ...",
 "estimated":true,"measured":false,"scores_measured":false,"context":8192,
 "hardware":{"cards":"mi50-32:3","arch":"gfx906","gpus":3,"vram_bytes":96000000000,
             "aggregate_bw_gbs":2370,"ram_gb":128,"source":"estimated"},
 "entries":[{"rank":1,"id":"qwen3-30b-a3b","family":"Qwen3-30B-A3B","fits":true,"quant":"Q6_K","prune":0,
             "quality":0.997,"speed":0.90,"size_gb":24.6,"vram_gb":25.0,"offload_gb":0,"kv_gb":0.4,
             "tok_s":235.3,"why":"fits on mi50-32:3 at 8192 ctx: Q6_K, ... (reference estimate, not measured)"},
            {"rank":4,"id":"deepseek-v3-671b","family":"DeepSeek-V3 671B-A37B","fits":false,
             "error":"...","why":"no plan on mi50-32:3: ..."}],
 "recommended":"qwen3-30b-a3b","warnings":["every number is a CPU reference estimate ..."]}
// Still open: the signed catalog with file sizes/scores/source dates, and POST /vj/v1/advisor/jobs.

// POST /vj/v1/advisor/jobs  {"entry_id":"..."} -> {"job_id":"...","state":"queued"}
// GET  /vj/v1/advisor/jobs/{id} -> {"state":"running","progress":0.4,"error":null,"model_id":null}

// POST /vj/v1/plan (step 4, p/vj215c) — the GET object, for a body the client chooses
{"cards":"mi50-32:3","context":8192,"tp":3}
// Every field optional. Unknown fields are a 400, so `goal` and `kv_bits` from the shape above are refused
// rather than ignored: the reference solver derives tp from the card spec and plans FP16 KV only. A body over
// 4096 bytes is a 413; `tp` must equal the card count of `cards` when both are present.
// -> the same PlanReport as GET: {"model","cards","plan","placement","model_facts","warnings"}

// GET /vj/v1/logs?since=0&limit=200
{"next":200,"entries":[{"ts":"...","level":"info","event":"request","request_id":"...",
  "status":200,"ttft_ms":0,"tpot_ms":0,"prompt_tokens":0,"completion_tokens":0}]}

// GET /vj/v1/doctor -> the `vegajet doctor --json` object (schema owned by VJ-213)
```

Rules: JSON only, `Cache-Control: no-store`, same auth as `/v1/*`; unknown query parameters ignored; errors use
the existing `{"error":{"message","type"}}` shape. Add each route to `core/server.cpp` behind its feature, not as
a stub returning fake data.

### 1.5 First version in this branch

`ui/` is a three-file SPA with hash routes (`#rig`, `#advisor`, `#plan`, `#chat`, `#api`, `#logs`), no build step,
no dependencies, no external requests.

- **Works now:** Rig from `/health` + `/v1/models` + `/metrics` (engine cards, GPU table, model facts); Chat with
  SSE streaming, reasoning, tool-call viewer, usage and stop; API snippets generated from the connected node; Logs
  as raw Prometheus text with auto-refresh; node URL + optional key in the header; light/dark via
  `prefers-color-scheme`; keyboard navigation, skip link, labelled controls, `aria-live` for connection and chat.
- **Explicitly unavailable:** Advisor catalog/download and Plan breakdown, both stating which CLI command is
  authoritative and why. They do not show fake numbers.
- **Served now:** `vegajet serve` answers `GET /` (app shell) and `GET /ui/*` (plus the root `/app.js`,
  `/style.css` aliases) from the bytes embedded at build time, with `Cache-Control: no-cache`, an `ETag` from the
  git revision, `nosniff`, `no-referrer` and the strict CSP of §1.2. Opening `ui/index.html` from disk still works
  for UI work without a rebuild.
- **Not included:** settings persistence beyond node URL and session key, multi-node tabs, i18n, TLS, any chart
  library.

### 1.6 Tests

`tests/python/test_ui_static.py` (registered as ctest `test_ui_static` by `cmake/lanes/ui.cmake`) checks:

- assets exist, are non-empty, carry `SPDX-License-Identifier: AGPL-3.0-only`;
- `index.html` references both assets, has `lang`, viewport, skip link and `<main>`;
- no external `src`/`href`, no inline `<script>`/`<style>`, no `on*=` handlers (CSP safety);
- every `input`/`textarea`/`select` has an id and a matching `<label for>`;
- every `$("id")` used by `app.js` exists in `index.html`;
- every route literal in `app.js` (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/messages`, `/metrics`,
  `/vj/v1/rig`, `/vj/v1/plan`, `/vj/v1/advisor`) exists as a string in `core/server.cpp`, and the routes the UI
  promises are all used;
- the Advisor pane renders a ranked table with the columns the route returns, a labelled cards/context form and
  `role="status"`/`role="alert"` regions, and the Plan pane POSTs exactly `{cards, context}` — no inline handler;
- the stylesheet has both color schemes, `:focus-visible`, and reduced-motion handling.

`tests/python/test_advisor_catalog.py` (ctest `test_advisor_catalog`, registered by `cmake/lanes/ui_embed.cmake`)
checks that the literal catalog key list in `cli/ui_api.cpp` and the entries of `planner/catalog.cpp` are the same
keys in the same order, so a model added on one side cannot silently vanish from the ranking.

`tests/test_server_ui.cpp` (registered as ctest `test_server_ui` by `cmake/lanes/ui_embed.cmake`) is the route
test, CPU only and model-free: it boots `core/server` on an ephemeral loopback port with a stub `GenerateFn` and
checks `GET /` is HTML with the CSP (no `http:`/`https:`/`*` source), `GET /ui/app.js` and `/app.js` are the same
JavaScript with `text/javascript`, `/style.css` is CSS, `/ui/missing.js` and `/ui/../CMakeLists.txt` are 404,
`HEAD /` keeps `Content-Length` and drops the body, a matching `If-None-Match` is 304 without `Content-Length`, a
`POST` to an asset is 405, and the assets stay reachable without the API key while `/health` still answers 401.

Browser smoke (manual, five minutes, no GPU): run `python3 -m http.server` in `ui/` plus any static mock of the
four routes, then check Rig, a chat turn with `stream: true`, copied snippets, Logs refresh, and keyboard-only
navigation. Do this before every UI commit; the static test cannot catch a broken event handler.

### 1.7 Acceptance mapping

| A | State after this branch | Remaining work |
|---|---|---|
| A1 | yes (`GET /` and `GET /ui/*` served from the binary; `test_server_ui`) | none |
| A2 | yes against current server; GPU rows need `--metrics-hw` | `/vj/v1/rig` optional |
| A3 | yes | none |
| A4 | yes | none |
| A5 | partial (raw metrics only) | `/vj/v1/logs`, `/vj/v1/doctor` |
| A6 | no (honest empty state) | VJ-214 + advisor routes |
| A7 | no (honest empty state) | planner route |
| A8 | yes (static test + smoke) | axe/contrast audit in the gate |
| A9 | yes (strict CSP on every asset response; no external source) | none |

VJ-215 can be marked done only when A1-A9 are all observed. A1/A2/A3/A4/A8/A9 are close; A5/A6/A7 are the real work
and they are backend-dependent, which is why the integration order in §4 starts the routes before the polish.

---

## 2. VJ-216 — Windows client `vegajet.exe`

### 2.1 The constraint, stated once

The engine talks to Linux `/dev/kfd` through raw AQL queues. That device does not exist on Windows; MI50/MI60/MI100
have no AMD Windows compute driver, and WSL2 does not expose the device for these cards. Therefore the Windows
artifact is **a client**, not an engine: UI shell + advisor view + CLI, all over HTTP to a VegaJet node on the LAN
or in a Linux VM on the same box. It never opens a GPU, never loads weights, and must say so if asked to.

Do not recommend VBIOS cross-flashing; do not ship VBIOS images. The UI and client copy must not imply native
MI50 acceleration.

### 2.2 What is portable

| Source | Uses | Verdict | Work |
|---|---|---|---|
| `core/json_lite.hpp` | stdlib only | portable | none |
| `cli/chat_repl.cpp` | POSIX `isatty`/`STDIN_FILENO` (`:313-317`), ANSI escapes | portable logic | console shim: `_isatty`, `_fileno`, enable VT processing |
| `cli/http_mini.cpp` | `netdb.h`, `sys/socket.h`, `unistd.h`, `close`/`send`/`recv` | portable logic, POSIX transport | Winsock implementation behind the same `http::request/get` API; `WSAStartup`, `closesocket`, `WSAGetLastError`, `SO_RCVTIMEO` as `DWORD` |
| `cli/tui_top.cpp` | `sys/ioctl.h`, `TIOCGWINSZ`, `isatty` | optional in v1 | `GetConsoleScreenBufferInfo` shim, or exclude `top` from the first client build |
| `cli/inspect.cpp` + `core/gguf_reader.*` | stdio file reads, endian helpers | portable | `_setmode(_fileno(stdin), _O_BINARY)` for piped input |
| `cli/plan_rig.cpp` + `core/rig_planner.*` | stdlib math + GGUF parsing | portable | can be used locally for offline plan estimates; no device |
| `cli/serve_cmd.cpp`, `core/server.cpp`, `core/kfd_*` | epoll, eventfd, `/dev/kfd`, ioctls | **not portable** | excluded from the Windows build |
| `cli/main.cpp` | pulls `models/ornith`, doctor, KFD | not portable | new `cli/client_main.cpp` with `chat`, `ui`, `inspect`, `plan` only |

New files: `cli/net.hpp` (the small socket interface), `cli/http_win.cpp` and `cli/http_posix.cpp` (the two
implementations), `cli/console.hpp` plus `cli/console_win.cpp` / `cli/console_posix.cpp`, `cli/client_main.cpp`,
`cmake/toolchains/mingw-w64-x86_64.cmake`, and a `VEGAJET_CLIENT_ONLY` branch in the top-level CMake.

`cli/net.hpp` stays tiny:

```cpp
namespace vegajet::cli::net {
bool startup(std::string* err);              // WSAStartup on Windows, no-op on POSIX
int  connect_tcp(const std::string& host, uint16_t port, int timeout_ms, std::string* err);
int  send_all(int fd, const char* data, std::size_t n, std::string* err);
int  recv_some(int fd, char* buf, std::size_t n, std::string* err);
void close_socket(int fd);
}
```

`http_mini.cpp` keeps URL parsing, chunked decoding and SSE callbacks; only the socket calls move. That keeps
the Windows path testable on Linux by compiling the POSIX implementation, and the Winsock code has no protocol
logic to get wrong.

### 2.3 Build path: MinGW cross-compile vs MSVC

| | MinGW-w64 from Linux | MSVC on Windows |
|---|---|---|
| Build host | existing Linux CI / dev box | windows-latest runner or a Windows machine |
| Output | one static `.exe` (`-static -static-libgcc -static-libstdc++`) | `.exe` plus VC runtime unless `/MT` |
| Reproducibility | same compiler family and flags as the Linux CI | second toolchain to keep green |
| POSIX headers | present, so more of the current code compiles unchanged | stricter; catches non-portable includes |
| Debugging | gdb/lldb cross setup is awkward | native debugger, better crash dumps |
| Recommendation | **release artifact** | **compatibility gate in CI** |

Ship the MinGW build: it cross-compiles from the same tree, produces a single file with no redistributable, and
does not add a Windows machine to the release loop. Keep an MSVC job because it is the best detector of accidental
POSIX assumptions and because some users will build with Visual Studio.

Toolchain file:

```cmake
set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR x86_64)
set(CMAKE_C_COMPILER x86_64-w64-mingw32-gcc)
set(CMAKE_CXX_COMPILER x86_64-w64-mingw32-g++)
set(CMAKE_RC_COMPILER x86_64-w64-mingw32-windres)
set(CMAKE_FIND_ROOT_PATH /usr/x86_64-w64-mingw32)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
```

CMake target:

`VEGAJET_CLIENT_ONLY` must exclude every GPU/server target and GPU test from configuration. Do this by wrapping
the existing target/test block in `if(NOT VEGAJET_CLIENT_ONLY) ... endif()` rather than returning early from
`CMakeLists.txt` (an early return would skip `enable_testing` and the lane includes). The client target itself:

```cmake
if(WIN32)
    set(VJ_CLIENT_PLATFORM cli/http_win.cpp cli/console_win.cpp)
else()
    set(VJ_CLIENT_PLATFORM cli/http_posix.cpp cli/console_posix.cpp)
endif()

add_executable(vegajet_client
    cli/client_main.cpp cli/chat_repl.cpp cli/http_mini.cpp
    cli/inspect.cpp cli/plan_rig.cpp core/gguf_reader.cpp core/rig_planner.cpp
    ${VJ_CLIENT_PLATFORM})
target_include_directories(vegajet_client PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(vegajet_client PRIVATE cxx_std_20)
if(WIN32)
    target_link_libraries(vegajet_client PRIVATE ws2_32)
    target_compile_definitions(vegajet_client PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
set_target_properties(vegajet_client PROPERTIES OUTPUT_NAME "vegajet")
```

`http_mini.cpp` keeps the protocol and calls the socket functions implemented by `http_win.cpp` /
`http_posix.cpp`; `console_*` provides `isatty`, the standard-input descriptor, terminal width and ANSI
enablement. `VEGAJET_CLIENT_ONLY=ON` is the switch the Windows CI uses.

### 2.4 Client behaviour

```
vegajet ui    [--node URL] [--api-key-env VAR]      open the node's web UI in the default browser
vegajet chat  [--node URL] [--model NAME] [--system TEXT] [--once "PROMPT"]
vegajet top   [--node URL]                          optional in v1
vegajet inspect FILE                                local GGUF metadata, no device
vegajet plan  FILE --tp N --ctx T                   local estimate, no device
```

- `--node` default `http://127.0.0.1:8080`; config at `%APPDATA%\vegajet\client.json` stores recent nodes,
  last model, and UI preferences. The key is read from `VEGAJET_API_KEY` (or the variable named by
  `--api-key-env`) and is **not** written to the config by default. Command-line keys appear in process listings
  and shell history; accept `--api-key` for compatibility but print a warning.
- Startup probe: `GET /health`; if it fails, print the URL tried, the OS error, and a firewall hint. A Windows
  first run triggers a Defender Firewall prompt only for inbound listeners; the client is outbound, so no rule is
  needed for it. The node may need an inbound rule.
- `vegajet ui` opens `http://<node>/` in the default browser. If the node predates the embedded UI, it explains
  that the node needs a newer build and prints the API base URL.
- TLS: v1 is plain HTTP on a trusted LAN. For WAN, require a TLS-terminating reverse proxy and document the URL
  shape; do not add a second TLS stack to v1. The client must not silently downgrade a configured `https://` URL.
- No auto-update in v1; publish a SHA-256 next to the `.exe` and sign it when a certificate exists (code signing
  is a release decision, not a build blocker).

### 2.5 Windows CI

New workflow `.github/workflows/windows-client.yml`:

```yaml
name: Windows client
on:
  push:
  pull_request:
jobs:
  mingw:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: sudo apt-get update && sudo apt-get install -y --no-install-recommends cmake ninja-build g++-mingw-w64-x86-64
      - run: >-
          cmake -S . -B build-mingw -G Ninja -DCMAKE_BUILD_TYPE=Release
          -DVEGAJET_CLIENT_ONLY=ON
          -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/mingw-w64-x86_64.cmake
      - run: cmake --build build-mingw --target vegajet_client
      - run: python3 tests/python/test_ui_static.py
  msvc:
    runs-on: windows-latest
    steps:
      - uses: actions/checkout@v4
      - run: cmake -S . -B build-msvc -A x64 -DVEGAJET_CLIENT_ONLY=ON
      - run: cmake --build build-msvc --config Release --target vegajet_client
      - run: build-msvc/Release/vegajet.exe --version
      - run: python tests/client/test_windows_client.py build-msvc/Release/vegajet.exe
```

`tests/client/test_windows_client.py` (stdlib only) starts a mock `/health` + `/v1/chat/completions` SSE server on
`127.0.0.1:0`, runs `vegajet.exe chat --node http://127.0.0.1:<port> --once "hi"`, and asserts the streamed text
and exit code. That exercises the Winsock path without a GPU or a Linux node; the LAN test stays manual.

### 2.6 Acceptance mapping (VJ-216)

"Connects to rig over LAN" is observed by: run `vegajet serve` on the rig, copy the printed URL, run
`vegajet.exe chat --node http://<rig>:8080 --once "hello"` on a Windows machine on the same LAN, and open
`vegajet.exe ui --node http://<rig>:8080`. Record the Windows version, the exe SHA-256, and the server's
`/health` output in the gate evidence. No GPU work on Windows is expected or allowed.

### 2.7 Done in branch `p/vj216`

Landed: a portable C++17 client, `vegajet_remote` installed as `vegajet` (`vegajet.exe` on Windows), with
`health`, `models`, `chat` (streaming SSE) and `status`, against a server URL plus an optional API key.

| File | Role |
|---|---|
| `client/win/net.hpp` | the socket interface: `startup`, `connect_tcp`, `send_all`, `recv_some`, `close_socket`, one `intptr_t` handle for both platforms |
| `client/win/net_posix.cpp` | BSD sockets (`getaddrinfo`, `SO_RCVTIMEO` as `timeval`, `MSG_NOSIGNAL`, `EINTR`) |
| `client/win/net_win.cpp` | Winsock2 (`WSAStartup`, `closesocket`, `WSAGetLastError`, `SO_RCVTIMEO` as `DWORD`) |
| `client/win/http.cpp`, `http.hpp` | URL parsing, request framing, `Content-Length`/chunked decoding, incremental body sink; no platform code |
| `client/win/sse.hpp` | line splitting that survives arbitrary TCP chunk boundaries |
| `client/win/client_main.cpp` | subcommands, flag parsing, JSON output via `core/json_lite.hpp` (header-only, stdlib only) |
| `client/win/CMakeLists.txt` | own project: one target, no `vegajet_core`, no KFD, no HIP; drops `test_remote_client` on native builds |
| `cmake/lanes/vj216.cmake` | adds that subproject as `vegajet_remote` with `EXCLUDE_FROM_ALL`, so the GPU build is untouched |
| `cmake/toolchains/mingw-w64.cmake` | MinGW-w64 cross toolchain, single static `.exe` (`-static -static-libgcc -static-libstdc++`) |
| `.github/workflows/windows.yml` | MSVC job on `windows-latest` + MinGW cross job on `ubuntu-latest`, both non-blocking |
| `tests/client/test_remote_client.py` | 14 stdlib tests of the built binary against `tests/mock_v1_server.py` |

Decisions worth knowing:

- **One protocol implementation.** `http.cpp` only calls `net::*`; the Winsock file has no HTTP or SSE logic, so
  the CPU tests on Linux cover the framing that Windows ships.
- **`https://` is rejected, never downgraded.** The message names the two supported routes (TLS-terminating
  reverse proxy, or `clients/python/vegajet_client`), per §2.4. Exit code 2, so a script can tell a
  configuration error from an unreachable node (exit 1).
- **Key source.** `VEGAJET_API_KEY` (or the variable named by `--api-key-env`) wins; `--api-key` is accepted and
  prints a warning because a flag is visible in the process list and shell history. Nothing is written to disk.
- **`chat` sends `stream: true` and `stream_options.include_usage`.** Deltas go to stdout as they arrive; the
  token counts go to stderr after the trailing newline. Without `--once` it reads one user turn per stdin line
  and keeps the history client-side, matching the server's stateless request model.
- **`status`** is one screen: node URL, health plus round-trip milliseconds, model, queue, context (from
  `/health`, falling back to `/v1/models`), auth mode and client build.
- **Reuse, not a copy:** `core/json_lite.hpp` is included as a header only; the client target links no
  VegaJet library.
- **MinGW is not installed on the Linux box** (`which x86_64-w64-mingw32-g++` prints nothing) and the lane rules
  forbid a system-wide install, so no cross build was produced locally; `windows.yml` installs
  `g++-mingw-w64-x86-64` on the runner and is the place the artifact is proven. The toolchain file also works
  from a machine that has the package.

Verification observed on this box (CPU, no GPU, no model):

```
cmake -S . -B build-lane -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=ON
cmake --build build-lane --target vegajet_remote -j2
ctest --test-dir build-lane -R '^test_remote_client$' --output-on-failure
  → 1/1 Test #178: test_remote_client ... Passed   1.18 sec   100% tests passed
python3 tests/client/test_remote_client.py build-lane/client-win/vegajet
  → Ran 14 tests ... OK
```

Exact next step: push the branch, run `.github/workflows/windows.yml` once; when both jobs are green, delete the
two `continue-on-error: true` lines and make the workflow required. Then do the manual LAN acceptance of §2.6
(Windows machine, `vegajet.exe chat --node http://<rig>:8080 --once "hello"`) and record the Windows build
number, the exe SHA-256 and `/health`. Remaining open decision for the owner: whether to sign the `.exe` (release
decision, not a build blocker).

---

## 3. VJ-222 — Phase B gate to `v0.2.0`

### 3.1 Entry criteria and freeze

- All dependencies closed: VJ-201, VJ-209, VJ-210, VJ-211, VJ-212, VJ-213, VJ-214, VJ-215, VJ-216, VJ-218,
  VJ-219, VJ-220, VJ-221.
- Gate starts on a clean tree, on the gate commit, with no uncommitted lane work. Freeze merges for the gate
  window except reverts.
- Rig idle: no bench/eval jobs, GPUs at idle temperature, ECC counters captured before and after.
- Version bumped in `project(VegaJet VERSION ...)`, `CHANGELOG.md` updated, release notes drafted.

### 3.2 Checklist with exact commands

Run from the repo root of the gate checkout. Every step prints its own evidence; a red step stops the gate.

**1. CPU, warnings, sanitizers, privacy**

```bash
cmake -S . -B build-gate -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-gate -j "$(nproc)"
python3 tools/ci_regression.py --cpu-only --jobs "$(nproc)" --report ci-report.json
tools/privacy_audit.sh
```

Pass: `ci-report.json` shows `opt`, `san`, `selftests`, `privacy` all passing; the privacy script prints
`PRIVACY AUDIT: PASS`. The CPU stages never open a device.

Known blocker in this tree: `tools/privacy_audit.sh` stops at the tracked `CLAUDE.md` and `GEMINI.md` symlinks
with `unexpected non-file`. Fix the audit (allow a symlink whose target is a tracked regular file) or replace the
links before the gate; the UI lane did not change the security tooling.

**2. UI static test**

```bash
python3 -m unittest tests.python.test_ui_static
cmake -S . -B build-lane -G Ninja
ctest --test-dir build-lane -R test_ui_static --output-on-failure
```

Pass: `OK` from unittest and `100% tests passed` from ctest.

**3. API smoke (no GPU, mock engine)**

```bash
build-gate/vegajet serve --mock --port 8080 &
VJ_PID=$!
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/ | head -5
curl -fsS -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mock","messages":[{"role":"user","content":"hi"}],"stream":true}' \
  | grep -m1 '^data: \[DONE\]'
kill "$VJ_PID"
```

Pass: health `status: ok`, model list has one entry, `/` returns the UI html, and the stream contains a
`data: [DONE]` line.
A 401 without a key (once VJ-108 is in the gate build) is expected on non-loopback binds; loopback may stay
keyless. Record which policy this build enforces.

**4. UI acceptance (manual, scripted)**

On a machine on the LAN with only a browser:

1. Open `http://<rig>:8080/`; Rig shows model, queue and engine counters.
2. Tab through the header and all pages; focus is always visible; no control is reachable only by mouse.
3. Send a chat turn with streaming; text appears incrementally; Stop aborts; usage appears.
4. Open API, copy the curl snippet, run it in a terminal; it works unchanged.
5. Logs shows request counters and doctor warnings (or clearly says which route is unavailable).
6. Advisor: filter by goal, pick a model, start download; progress reaches "served".
7. Plan: move the slider; the bar and table re-plan without a page reload.
8. Toggle OS light/dark; reload; the page follows `prefers-color-scheme`.
9. Disconnect the network (keep LAN): the page still loads, no external request fails silently.
10. Repeat 1-7 with the browser at 400 px width; no horizontal scroll except code blocks.

Pass: all ten, with screenshots/notes in the evidence bundle. Any failure on 1-5 is a UI bug; 6-7 fail back to
the advisor/planner lane.

**5. GPU matrix and parity (rig)**

```bash
cmake -S . -B build-gate -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-gate -j "$(nproc)"
build-gate/vegajet doctor --json > gate-doctor.json
python3 tools/ci_regression.py --gpu-matrix 1,2,3 --preflight \
  --vegajet build-gate/vegajet --model "$VJ_MODEL" \
  --baseline-dir rig-results/baseline --report gate.json
```

`rig-results/baseline` holds the last accepted `tp1.json`, `tp2.json`, `tp3.json` scorecards (copy them from the
previous release gate; the directory is evidence, not a build product).

Pass: every TP size reports 0 B spill, 0 uncorrectable and 0 deferred ECC, a complete 32/32 code parity and a
complete 129/129 speculative parity, and throughput within the configured drop (default 2%). The preflight must
exit 0.

**6. Advisor accuracy and Windows client**

- VJ-214's report: predicted vs measured for at least two models, both within ±10%; attach the JSON.
- Windows: the CI artifacts from §2.5, plus one LAN run as in §2.6, with exe SHA-256 and Windows version.

**7. Install and first token on three distros**

```bash
./vegajet setup
vegajet doctor
vegajet models
```

Pass: a fresh supported box reaches a token in under 10 minutes (VJ-218's acceptance), no ROCm install, no
manual driver step. Test the three distros named in the release notes, not a fourth "similar" one.

**8. Evidence bundle and tag**

```bash
# after the 2026-12-01 owner decision (docs/NEEDS_DECISION.md DEC-004) the integrator cuts the tag,
# but only once every row above has an artifact in the bundle:
python3 tools/gate_evidence.py --gate B --rig-results <rig-results> \
    --ci-report ci-report.json --gate-night gate-night/B --version 0.2.0 \
    --extra gate.json:B6 --extra gate-doctor.json:B6-preflight --allow-missing B5 --allow-missing B7 \
    --allow-missing B8 --allow-missing B9
python3 tools/gate_evidence.py --verify gate-evidence/B     # sums, unlisted files, leaks
git status --porcelain          # must be empty
git tag -a v0.2.0 -m "VegaJet v0.2.0 Plug & Play"
```

The integrator pushes the tag and publishes the release; a lane never pushes. Attach `gate-evidence/B/`,
the Windows exe and its checksum, and the release notes to the draft release.

### 3.3 Failure handling

| Failure | Action |
|---|---|
| CPU test or sanitizer red | stop; fix or revert the offending merge; re-run stage 1 |
| UI manual step red (1-5) | stop; fix in the UI lane; re-run steps 2-4 |
| Advisor ±10% miss | stop; no tag with a known prediction regression |
| Spill / ECC / parity red | stop; hardware or kernel regression, not a doc fix |
| Throughput > 2% drop | stop; compare against baseline, decide revert vs accepted regression in writing |
| Install > 10 min | stop; VJ-218 acceptance is not met |
| Windows LAN connect fails | stop; VJ-216 acceptance is not met |

A failed gate is not "tag with known issues" unless the owner explicitly downgrades a criterion in writing.

---

## 4. Fastest integration order

The critical path is backend routes, not pixels. Build UI states first so each route lands into a page that
already handles loading/empty/error.

| # | Work | Why now | Depends |
|---|---|---|---|
| 1 | Static UI shell + test + ctest lane (this branch) | unblocks review and gives every later route a home | — |
| 2 | Server serves `ui/` (§1.2) — **done in `w3/uiserve`** | makes A1 true; `cmake/lanes/ui_embed.cmake` + `core/server.cpp` + `test_server_ui` | 1 |
| 3 | Auth/bind enforcement + CORS tightening (VJ-108) | cannot ship a LAN UI without it; also fixes the wildcard | server patch |
| 4 | `/vj/v1/logs` (+ doctor JSON behind `/vj/v1/rig`) — **done in `p/vj215-api`** | fills Logs; a `core/log` ring feeds it | 3 |
| 5 | `/vj/v1/rig` — **done in `p/vj215-api`** | removes Prometheus parsing from the UI for card inventory | 3 |
| 6 | Advisor routes (VJ-214) | unlocks A6 and the "pick/download" half of VJ-215; `/vj/v1/advisor` answers 501 until then | 3 |
| 7 | Plan route (VJ-200/201) — **done in `p/vj215-api`** (`?cards=`, `GET`, not the `POST` shape in §1.4) | unlocks A7; the slider still needs the `POST` shape | 3 |
| 8 | Windows socket shim + `client_main` | can start in parallel with 4-7; no dependency on them | 2 |
| 9 | Windows CI + mock chat test | makes the client mergeable | 8 |
| 10 | Rig validation and gate dry-run | finds gate failures early | 2-9 |

Parallelism: 4, 5, 6, 7 are independent once auth lands; 8 is independent of all backend routes because it only
speaks the existing HTTP routes. Do not serialize the Windows client behind the advisor.

---

## 5. CPU vs rig test plan

| Check | Where | GPU? | Command / method |
|---|---|---|---|
| UI static test | any CPU box | no | `python3 -m unittest tests.python.test_ui_static` |
| UI browser smoke | any CPU box + `vegajet serve` | no | `vegajet serve` in CPU/mock mode (route mock no longer needed) |
| Embedded UI routes | CPU | no | `ctest --test-dir build-gate -R '^test_server_ui$'` |
| Server route tests | CPU | no | `ctest --test-dir build-gate -R test_server_sse` and `-R test_observability_chat` |
| Windows client transport | Windows CI | no | mock SSE server + `vegajet.exe chat --once` |
| Cross-compile | Linux CI | no | MinGW build of `vegajet_client` |
| Metrics fields (`--metrics-hw`) | rig | yes | start serve, scrape `/metrics`, compare with sysfs readings |
| Rig page accuracy | rig + browser | yes | model, temp, power, ECC visible and plausible |
| Advisor ±10% | rig | yes | VJ-214 report |
| Plan prediction | rig | yes | VJ-201 acceptance, ±10% |
| Parity / spill / ECC / throughput | rig | yes | `ci_regression.py --gpu-matrix 1,2,3` |

Rule: never debug UI layout on the rig. The rig is for device data and performance only. Never run two GPU jobs
at once; use the rig queue wrapper for every command.

---

## 6. Iteration loop

One page or one route per loop, 30-45 minutes:

1. Pick the next open acceptance item (A1-A9).
2. Change only `ui/`, the test, or the one server branch; keep the diff reviewable.
3. `node --check ui/app.js` (syntax), then `python3 -m unittest tests.python.test_ui_static`.
4. For a served change: `cmake -S . -B build-lane -G Ninja` (only after CMake edits) and
   `ctest --test-dir build-lane -R test_ui_static`.
5. Browser smoke against the mock; keyboard-only pass; light and dark.
6. Commit with the SPDX header on new files and the trailer:

```
ui: <what changed>

<why, one paragraph>

Agent: deepseek
```

Definition of done per loop: the acceptance item is observable, the test covers the regression that would
silently break it, and no new external request or inline script was introduced. At the end of a session, leave a
handoff note listing open items and the exact command that reproduces the current state.

---

## 7. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Advisor route shape churns while the UI is written | rework | freeze the JSON in §1.4 before UI work; UI already degrades when absent |
| Prometheus metric names change | Rig blanks | defensive parser; move to `/vj/v1/rig` when it exists |
| Synchronous plan POST is slow on big models | UI stalls | timeout, cancel previous request, show last good plan with a "stale" badge |
| API key UX in a browser | users paste keys into URLs | sessionStorage only; never put the key in snippets; warn on non-loopback bind |
| Wildcard CORS survives to release | any site can drive a local node | tighten with VJ-108; add a gate check for `Access-Control-Allow-Origin: *` when a key is set |
| MinGW binary behaves differently from MSVC | only one path tested | keep both CI jobs; LAN test on a real Windows box |
| No TLS in v1 | credential/data exposure on WAN | LAN-only wording; reverse proxy documented; client refuses silent downgrade |
| Windows firewall confusion | "it doesn't connect" | client prints URL + OS error + inbound-rule hint; docs tested (VJ-220) |
| Embedding a new asset breaks the build | build break | not applicable: the generator emits hex byte arrays, so no delimiter or encoding can collide; a missing or empty asset fails the build with a clear message |
| Gate night discovers a missing acceptance | slip | dry-run the gate commands weekly from step 4 onward |

---

## 8. Done in this branch

- `docs/archive/plan/TECH_UI_WINDOWS_DOCKING.md` — this plan.
- `ui/index.html`, `ui/app.js`, `ui/style.css` — first VJ-215 slice: hash-routed Rig / Advisor / Plan / Chat / API /
  Logs; `/health`, `/v1/models`, `/metrics`, `/v1/chat/completions` and `/v1/messages`; SSE streaming with
  reasoning, tool calls, usage and stop; copyable API snippets; raw metrics log view; node URL + optional key;
  light/dark; labelled controls and keyboard navigation; no external requests.
- `tests/python/test_ui_static.py` (+ `tests/__init__.py`, `tests/python/__init__.py`) — asset, CSP, labelling,
  route-existence and color-scheme checks.
- `cmake/lanes/ui.cmake` — registers `test_ui_static` with ctest.
- `cmake/lanes/ui_embed.cmake` (new) — VJ-215 step 2: build-time asset embed into `vegajet_core`, plus ctest
  `test_server_ui`.
- `cmake/generate_ui_assets.cmake` (new) — `file(READ ... HEX)` generator for `generated/ui_assets.hpp`.
- `core/server.cpp` — serves `GET /` and `GET /ui/*` (root aliases too) from `vegajet::ui::kAssets` before the
  API-key check, with `ETag`/304, `no-cache`, `nosniff`, `no-referrer` and the strict CSP; `/favicon.ico` 204;
  unknown `/ui/*` 404; 405 for non-GET/HEAD. No new `ServerOptions` field.
- `tests/test_server_ui.cpp` (new) — CPU route test for the embedded UI.

Observed in this branch:

```
$ python3 -m unittest tests.python.test_ui_static
Ran 10 tests in 0.005s
OK

$ cmake -S . -B build-lane -G Ninja
-- Configuring done
-- Generating done

$ ctest --test-dir build-lane -R test_ui_static --output-on-failure
1/1 Test #150: test_ui_static ...................   Passed    0.10 sec
100% tests passed, 0 tests failed out of 1

$ ninja -C build-lane -j2 test_server_ui      # builds vegajet_core + the generated header
[3/3] Linking CXX executable test_server_ui

$ ctest --test-dir build-lane -R '^(test_server_ui|test_server_sse|test_server_tools)$' --output-on-failure
1/3 Test  #60: test_server_sse ..................   Passed    0.02 sec
2/3 Test  #97: test_server_tools ................   Passed    0.72 sec
3/3 Test #171: test_server_ui ...................   Passed    0.01 sec
100% tests passed, 0 tests failed out of 3
```

Not done here: the Windows port and CI, the gate run, the advisor ranking route.

### Done in branch `p/vj215-api` (VJ-215 step 3)

Routes, all behind the existing API key (`api_key_authorized`, same rule as `/health`), `Cache-Control: no-store`,
`GET`/`HEAD` only, JSON bodies in `docs/api/openapi.yaml`:

| Route | Source | Notes |
|---|---|---|
| `GET /vj/v1/rig` | `gpu_family::doctor_report_json(gpusel::sysfs_root(), model_id)` via `cli/ui_api.cpp` | Same object as `vegajet doctor --report` (schema_version 1, host.kernel, cards[].family/gfx_target/cu/vram_bytes/nominal, warnings) plus `model`. Inventory only. |
| `GET /vj/v1/plan?cards=mi50-32:3` | `planning::inventory` + `planning::solve` + `pack::place` over the served model's GGUF metadata | 200 with `plan`/`placement`/`model_facts`; 400 bad SKU/spec; 404 no model (`--mock`); 422 metadata outside the reference solver; 501 no handler. `cards` default `mi50-32:3`. |
| `GET /vj/v1/advisor?cards=…` | `cli/ui_api.cpp` `advisor_handler` (step 4) | Superseded in step 4: 200 with the reference catalog ranked by the CPU planner, one `why` per entry (§8 `p/vj215c`). The VJ-214 signed catalog stays the authority for measured scores. |
| `GET /vj/v1/logs?since=SEQ&limit=N` | `core/log` ring (`vegajet::recent_logs`) | 512 records × 1 KiB cap, fed by the lines `log()` emits (same levels as stderr), `limit` clamped to the ring, `since` exclusive, `next` is the new cursor. `Bearer <token>` and `api_key`/`token`/`secret`/`password`/`authorization` values are replaced with `<redacted>` at retain time. |

Decisions and why:
- **No new dependency in `vegajet_core`.** The data sources live in `cli/ui_api.{hpp,cpp}`; the core server takes
  `ServerOptions::rig_json` / `plan_json` handlers (`serve::UiBody`), so `vj_planner`, `vj_gpu_family` and
  `vj_placement` are linked into `vegajet_cli` and the route test only — the ~20 tests that link `vegajet_core`
  stay unchanged.
- **One serializer per number.** GGUF→`ModelBudget` and `Plan`→JSON moved to `core/plan_report.hpp` (header-only)
  and `cli/reference_plan.cpp` now calls it, so the CLI and the route cannot drift.
- **Plan route is `GET ?cards=`, not the `POST {model,tp,ctx,kv_bits}` shape in §1.4.** The model is the one the
  server has loaded, and a `GET` needs no JSON body or CSRF story. The `POST` shape (goal, kv_bits, slider) is the
  next step and is additive.
- **Logs read memory, never a file** (open decision 5 is now settled for this step): a bounded ring avoids the
  JSONL rotation/secret problem entirely, at the cost of losing lines after a restart.
- **`doctor_report_json` gained an optional `model` argument** (default empty, `cli/hardware_report.cpp` unchanged
  in behaviour) so the Rig page gets one object instead of two.

Evidence (CPU, `build-lane`):

```
$ ctest --test-dir build-lane -R '^(test_server_vj_api|test_server_ui|test_ui_static|infra_config|test_autopack_placement|test_gpu_family|test_hardware_report|planner_unit|planner_python_parity)$' --output-on-failure
test_server_vj_api ... Passed      # rig+plan from fixtures, 400/404/422, advisor 501, redaction, ring bound, auth, HEAD/405/404
test_server_ui ... Passed          # assets still public, data routes still gated
test_ui_static ... Passed          # every route app.js uses exists in core/server.cpp
test_autopack_placement ... Passed # reference_plan still plans through the shared header
```

Not covered: the Plan page against a real GPU-served model (needs the rig), a real `--cards` sweep, and the
advisor. Next step: `POST /vj/v1/plan` with `{model, cards, ctx, kv_bits}` (cached by that tuple) so the Plan page
gets the slider, then the VJ-214 advisor ranking route.

---

### Done in branch `p/vj215c` (VJ-215 step 4: advisor, POST plan, CORS)

What changed:

| Area | Source | Notes |
|---|---|---|
| `GET /vj/v1/advisor?cards=&ctx=&limit=` | `cli/ui_api.cpp` (`advisor_handler`), `planning::catalog_model` + `planning::solve`, `autodef::host_ram_gb` | 200 with `source`/`hardware`/`entries`/`recommended`/`warnings`. One entry per `planner/catalog.cpp` model, `fits` first ordered by estimated quality then tok/s, refused entries after them with the solver's `error`. Every entry carries a one-sentence `why` built from the plan numbers. 400 for a bad card spec, `ctx` clamped to 512..1048576, `limit` to 1..20. `estimated/measured/scores_measured` say plainly that nothing was probed, downloaded or measured — this is **not** the VJ-214 signed catalog. |
| `POST /vj/v1/plan` | `core/server.cpp` (`parse_plan_request`) + `cli/ui_api.cpp` (`plan_post_handler`) | Same object as the GET, from `{"cards","context","tp"}`. Validated server-side: body ≤ 4096 bytes (413), JSON object (400), unknown fields 400 (so `goal`/`kv_bits` are refused, not ignored), `context` 512..1048576 integer, `tp` 1..8 and equal to the card count of `cards`. GET and POST share `plan_body()`, so the two cannot drift. 501 without a handler, 404 on a `--mock` server. |
| CORS | `core/cors.{hpp,cpp}` (new), `core/server.cpp`, `cli/serve_cmd.cpp`, `core/config.{hpp,cpp}` | The unconditional `Access-Control-Allow-Origin: *` is gone from `http_response` **and** the SSE head. Empty allow-list (default) = no header at all. `--cors-origin` (repeatable) > `VEGAJET_CORS_ORIGINS` > `cors_origins` file key, one list wins as a whole. Exact match only (`https://host:port`, no path, no wildcard — an invalid entry is exit 2 at startup). `Vary: Origin` on allowed responses; `OPTIONS` answered before the API-key check (a preflight carries no credentials) with 204 and CORS headers only for a listed origin. |
| Advisor pane | `ui/index.html`, `ui/app.js`, `ui/style.css` | Cards + context form, a `#advisor-rank` table (rank, model, quant, VRAM, offload, tok/s, quality, why), the node's `source` line and `recommended` id, `role="status"`/`role="alert"` regions, no inline script or handler (CSP stays `script-src 'self'`). The Plan pane now POSTs `{cards, context}` and falls back to GET on 405/501. |
| Tests | `tests/test_server_vj_api.cpp`, `tests/python/test_ui_static.py`, `tests/python/test_advisor_catalog.py` (new), `cmake/lanes/ui_embed.cmake` | See below. |

Decisions and why:

- **The advisor ranks the in-binary reference catalog, not `catalog/*.json`.** The C++ side has no reader for the
  JSON catalog (no JSON dependency in `vegajet_core`, and `include/vegajet/planner.hpp` is frozen for this lane),
  but `planning::catalog_model()` already carries the eight budgeted entries the planner itself uses. Ranking those
  is the only version that cannot invent provenance, and the response says so in `source` and in `warnings`. A
  literal key list in `cli/ui_api.cpp` mirrors `planner/catalog.cpp`; `test_advisor_catalog` fails if the two drift.
- **`goal` and `kv_bits` are rejected, not ignored.** §1.4 lists them, but the reference solver derives `tp` from
  the card spec and plans FP16 KV only. A silently ignored slider is worse than a documented 400 — the UI does not
  send them, and the error names the accepted fields.
- **`tp` is checked against `cards`.** `{"cards":"mi50-32:3","tp":2}` is a 400 with the card count in the message,
  so the two numbers cannot disagree while both look authoritative.
- **Preflight before the key, everything else after.** With an allow-list configured, a 401 on `OPTIONS` would make
  every cross-origin UI unusable (browsers send no credentials on a preflight). `OPTIONS` returns no data, so
  moving it above the key check leaks nothing; `GET`/`POST` keep the exact previous auth rule.
- **One CORS list per deployment, not a merge.** Layers are chosen whole (flag, else env, else file) so a tightened
  flag cannot be diluted by a stale file entry.
- **The static assets stay CORS-free.** An allow-listed externally hosted UI loads its own copy of `ui/`; the
  embedded one is same-origin by construction.

Evidence (CPU, `build-lane`, `-DVEGAJET_CPU_ONLY=ON`):

```
$ ctest --test-dir build-lane -R '^(test_server_vj_api|test_server_ui|test_ui_static|test_advisor_catalog|infra_config|test_autopack_placement|test_gpu_family)$' --output-on-failure
1/7 Test #159: test_gpu_family ..................   Passed    0.08 sec
2/7 Test #163: infra_config .....................   Passed    0.01 sec
3/7 Test #190: test_ui_static ...................   Passed    0.11 sec
4/7 Test #191: test_server_ui ...................   Passed    0.01 sec
5/7 Test #192: test_server_vj_api ...............   Passed    0.03 sec
6/7 Test #193: test_advisor_catalog .............   Passed    0.09 sec
7/7 Test #197: test_autopack_placement ..........   Passed    0.53 sec

100% tests passed, 0 tests failed out of 7

$ python3 tests/test_cli_reference.py
Ran 4 tests in 0.104s
OK (skipped=1)
```

`test_server_vj_api` now covers: GET plan/rig, POST plan 200 for `{cards,context}` and `{cards,tp}`, 400 for an
unknown field / `goal` / `kv_bits` / `tp` mismatch / `context` out of range / a non-integer `context` / invalid
JSON / an array body / an empty body, 413 for 5000 bytes, 404 on a `--mock` server for both verbs, 501 without a
handler, advisor 200 with 8 ranked entries (fitting ranks contiguous from 1, quality never increasing down the
list, `recommended` equal to the first entry, every entry explained), advisor 400 for a bad SKU, `limit` and `ctx`
clamping, advisor POST 405, no `Access-Control-Allow-Origin` on any default response, an allow-list server that
answers `Origin` and preflight (before the key check) only for the listed origin, and the `cors::` parse/precedence
rules (wildcard, path, scheme, port rejected; flag > env > file).

Not covered: the VJ-214 signed catalog, download/pack jobs (`POST /vj/v1/advisor/jobs`), the `goal`/`kv_bits`
sliders, and a real GPU-served model. Next step: cache the plan by its `{cards,context,tp}` tuple so the Plan
pane's slider does not re-read metadata, then serve the signed catalog and the job routes behind `--advisor-url`.

---

## 9. Open decisions

1. **Advisor route owner and freeze date.** The UI shape in §1.4 needs VJ-214 to agree before the download job
   API is implemented; otherwise the page ships with a permanent empty state.
2. **Auth ordering — decided.** Static assets are served unauthenticated (before the API-key check); every data
   route stays behind the key. A cookie gate would need CSRF work and buys nothing: the assets are public code.
   Revisit only if a deployment must hide the UI itself, which a loopback bind or a reverse proxy already does.
   Still open from VJ-108: dropping the unconditional `Access-Control-Allow-Origin: *` when a key is set.
3. **CORS policy.** Same-origin only (recommended) vs. an explicit origin allow-list for a separately hosted UI.
4. **Plan endpoint latency budget — measured, not solved.** `GET /vj/v1/plan` re-reads the model header and re-runs
   the solver per request: metadata only (no payload), so it is milliseconds on a local disk. The slider's `POST`
   shape still needs the sub-200 ms budget and a cache keyed by `(model, cards, ctx, kv_bits)`.
5. **Log retention — settled for step 3.** `/vj/v1/logs` reads a 512-record in-memory ring in `core/log` and never
   the JSONL file: no rotation handling, no path in the response, lines are lost on restart. Raising the size is a
   constant (`kLogRingCapacity`), not a new mechanism. The privacy invariant (no prompt/reply text) is not
   negotiable, and secrets are redacted before a line enters the ring.
6. **Windows signing.** Sign the exe when a certificate exists; until then publish SHA-256 and document
   SmartScreen's first-run warning.
7. **Privacy-audit symlinks.** The audit currently rejects the tracked `CLAUDE.md`/`GEMINI.md` links, so the gate
   cannot pass step 1 as written. Decide whether to teach the audit about symlinks or drop the links; this blocks
   the gate evidence, not the UI.
