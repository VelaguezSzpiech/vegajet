# Nano-Vibe

Optional Mistral 5 Nano Fast server profile with native Mistral Tekken v15 tool
calling for Mistral Vibe. It is a separate, off-by-default profile: the protected
Nano production release, its default launchers, Pi configuration, and swarm/loop
scripts are not modified.

## What changes

- Tool-aware requests use the checkpoint's native `[AVAILABLE_TOOLS]`,
  `[TOOL_CALLS]`, `[ARGS]`, and `[TOOL_RESULTS]` tokens.
- Assistant tool calls and tool results are rendered in the same format as
  `mistral_common` v15. Generated calls are parsed from token IDs, not marker
  text scraped out of prose.
- Unknown, malformed, non-finite-JSON, mixed valid/invalid, and incomplete calls
  are never emitted for execution. A call requires EOS; an empty argument list
  must be an explicit JSON object such as `{}`.
- `X-Nano-Profile` is required to opt in to native v15 handling and must match
  the resident profile. Vibe uses this to fail fast instead of sending a prompt
  to the wrong context geometry.
- Native tool-aware requests default to 16,384 generated tokens. Legacy requests
  keep the production default of 4,096.
- Every request without `X-Nano-Profile` uses the original production encoder
  and decoder unchanged, even if it carries tools, `response_format`, tool-call
  history, or a non-boolean `parallel_tool_calls`. This preserves the existing
  `nano-delegate`, `pi-nano`, and `nano-loop` Fast-worker path.

This is a protocol/harness change, not an engine speed change. It makes no
throughput or quality claim. Engine binaries, code objects, weights, sampling,
power limits, heat guards, and GPUQ policy remain the production ones.

## Files and state

- Source: `/srv/dev/projects/nano-vibe`
- Sessions: `/srv/ai/work/nano-vibe/sessions-<profile>-<weights>`
- Telemetry: `/srv/dev-bulk/nano-vibe/telemetry`
- Loopback endpoint: `http://127.0.0.1:8137/v1`
- Launchers: `nano-vibe-fast` (Q8) and `nano-vibe-fast-turbo` (Turbo)

The launcher verifies the production and engine-bank `SHA256SUMS`, then the
Nano-Vibe package `SHA256SUMS`. It uses separate session and telemetry state.
It accepts `--heretic` only; `--preload` is deliberately unsupported until
verified fixtures exist for each engine bank. No unverified fixture path is used.

## Run

Check that port 8137 and the GPU queue are free, then start one profile in a
persistent terminal:

```bash
export PATH="$HOME/.local/bin:$PATH"
gpuq status
nano-vibe-fast
```

In another terminal:

```bash
export PATH="$HOME/.local/bin:$PATH"
nano-delegate --status --wait 300
curl --noproxy '*' -fsS http://127.0.0.1:8137/v1/models
```

The launcher reserves all three MI50 cards through `gpuq` at 175 W with the
standard 30-minute Fast lease. Stop it with Ctrl+C when finished and confirm
release with `gpuq status` and `gpuq explain --cards 0,1,2`. Do not start a
second Nano profile while this one owns port 8137.

Fast context limits include prompt and output: 1,048,576 positions at one or two
active chats, 524,288 at three, and 262,144 at four. The server admits and clamps
against the actual active-chat count.

## Vibe configuration

The verified user-level configuration in `$HOME/.vibe/config.toml` uses:

- `active_model = "nano"`;
- provider `nano-vibe`, `http://127.0.0.1:8137/v1`, generic backend;
- header `X-Nano-Profile: fast` (use `fast-turbo` only with the Turbo launcher);
- model `mistral-5-nano`, alias `nano`;
- text only, 1,048,576 maximum context, 16,384 output cap;
- reasoning levels `low`, `high`, and `max`, default `high`.

`$HOME/.vibe/agents/nano.toml` defines the explicit general-purpose
`nano` subagent at high effort without narrowing tools. A generic child with no
`config_name` inherits the Nano main-session model. Existing built-in/catalog
models remain enabled: no `allowed_models` restriction or catalog/builtin
disable was added, and the theme and tool allowlists are unchanged. The
pre-edit config is backed up at `$HOME/.vibe/config.toml.bak`.

Start the server before starting Vibe. A new session is the simplest way to load
both the model and the new subagent list. In an existing pinned session, use
`/reload` and `/model nano` for the main model; start a new session if the
`nano` subagent is not listed.

## Compatibility and limits

- In native mode, `tool_choice="auto"` is supported; forced/named tool choice is
  rejected rather than silently misrendered. Native `parallel_tool_calls` accepts
  a boolean. Legacy requests ignore these fields as production did.
- Input is text-only. Image parts are rejected; the Vibe model declares
  `supports_images = false` and the provider sets `tool_result_images = false`.
- Reasoning input maps `low`→`low`, `medium`→`high`, `high`→`high`,
  `xhigh`/`max`→`max`, and `off`/`none`→no reasoning block. The `off` rendering
  is golden-tested offline but was not live-probed; the verified Vibe model does
  not offer `off`.
- This package provides Fast profiles. The protected golden ten-slot and staged
  launchers remain separate; use them when a Fast Vibe profile is not running.
- The server remains loopback-only and rejects browser Origin requests.

## Offline verification

```bash
cd /srv/dev/projects/nano-vibe
python3 -B -m unittest discover -s tests -p 'test_*.py' -v
$HOME/.local/share/uv/tools/mistral-vibe/bin/python -B -m unittest \
  discover -s tests -p 'test_vibe_stream.py' -v
python3 -m py_compile nano_vibe.py v15_protocol.py m5n_tok.py
bash -n nano-vibe-launcher
sha256sum --quiet -c SHA256SUMS
```

The system-Python suite has 24 passing tests and skips only the Vibe-adapter
module; the second command runs that module with Vibe's own installed runtime
(2 passing tests). Tests cover 39 valid `mistral_common` golden renders plus all
supplied invalid-history cases, every tool-argument golden, explicit rejection
of all three image goldens, native output-parser truncation/non-finite/atomicity
edge cases, header-only request classification, swarm effort defaults, legacy
behavior against the production module, and direct launcher execution/shebang.
The Vibe-runtime tests replay the exact `stream_chunks` payloads through
`OpenAIAdapter` and verify call indices and argument accumulation.

## Live verification

The follow-up independent protocol/safety review returned `VERDICT: PASS`.
Hash-verified evidence is under `/srv/dev-bulk/nano-vibe/evidence-01a2cef8`:

- `direct/summary.json`: native weather call and tool-result follow-up, profile
  mismatch and native validation HTTP 400s, and unheadered legacy prompt-length
  equivalence with tools, `response_format`, and non-boolean parallel settings.
- `real-main/summary.json`: the real user config ran a main-session Nano Bash
  tool roundtrip.
- `real-explicit/summary.json`: the real `nano` subagent ran Bash; its export
  records `agent_type = "nano"` and `model = "mistral-5-nano"`.
- `real-generic/summary.json`: a generic child with no `config_name` inherited
  `mistral-5-nano` from the Nano main session and ran Bash.
- `legacy-loop/run/results.jsonl`: the existing one-item `nano-loop map` passed
  its exact checker. `nano-delegate --profile fast` and
  `pi-nano --profile fast --no-session` also returned their expected markers.

The real-config probes disabled telemetry, update checks, connectors, and model
catalog discovery to avoid unrelated network activity; they used the real Nano
provider/model/agent files. Existing non-Nano catalog models were not live
re-tested. No throughput or quality claim is made.

## Provenance

`nano_vibe.py` and `m5n_tok.py` begin as byte-identical copies of the Fast
production files (production `nano.py` SHA-256
`19d68f14e0ffbd6cd12ce1c8bc0bc97216c46b28dfddd3b749d549d7f2dd22ff`).
The new protocol module is isolated in `v15_protocol.py`.

Golden fixtures and the reference template were copied from the local
`/srv/dev/projects/strata-ref` NemoChonk tests, which records their comparison
against `mistral_common` 1.13 Tekken v15 rendering. See `tests/data`.
The production-derived files retain AGPL-3.0-only licensing.
