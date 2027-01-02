---
name: client-hop-payload-verification
description: "Prove what a local agent client (OMP/opencode-style) actually sends to a self-hosted OpenAI-compatible engine, with no model and no GPU, using a capture endpoint plus a control run."
---

# Client-hop payload verification (no model, no GPU)

Use when a claim about client behaviour must be checked: "our harness sets temperature", "thinking is off", "the client re-sends history unchanged". The engine's own log is the final proof but needs a GPU; the *client* hop can be proven on any machine.

## Method

1. **Capture endpoint** on the exact URL the client hardcodes (often `127.0.0.1:<port>/v1`): accept `GET /v1/models`, `POST /v1/chat/completions`, write every request body to `req-NNN.json`, and answer with a minimal SSE stream (role delta, one content delta, `finish_reason`, `[DONE]`, plus a usage chunk when `stream_options.include_usage` is set). Reference implementation: `$MNT/coding/projects/ornith-mtp-qual-d40a54/harnesses/mock-endpoint.py`.
2. **Drive one real client session** against it (the project's own harness, not a curl) so request rendering, tool serialization and settings all take part.
3. **Control arm**: re-run with the setting under test removed or inverted. Without the control, "the value is present" and "the client always sends it" look identical. A control that produces the opposite observation is what turns a correlation into a cause.
4. **Check fields programmatically** (`--check` mode that asserts the expected values and prints PASS/FAIL) rather than eyeballing JSON.
5. Expect the client session to fail at the end (a mock calls no tools and edits no files). Judge the captured bodies, not the harness exit code.

## Getting multi-turn bodies (tool-result continuations)

Have the mock answer the first N requests with a tool call the client will execute harmlessly - e.g. `read` on a real file in its cwd - then plain text. The client then sends genuine tool-result continuations, which is where history rewriting shows up.

## Comparing conversation histories (finding prefix invalidators)

Load consecutive bodies and compare `messages` element by element; report the first differing index, then the first differing character inside it. This is how a client-side in-place rewrite (a pruned tool result replaced by a placeholder) is distinguished from a pure append: the engine's prefix cache cannot survive the former. Also compare `tools` order and every sampling/limit field between requests - a tool-list reorder is a classic prefix destroyer.

## Rules

- Bind only to loopback; refuse non-local URLs in the harness.
- Never let the mock emit a `bash`/`edit` tool call: the client executes it for real.
- A verified client hop is not a verified engine hop. State which one was proven, and keep the engine-side check (its own log line) as the remaining step.
- Record the raw bodies next to the write-up; a later session must be able to re-derive the conclusion without you.
