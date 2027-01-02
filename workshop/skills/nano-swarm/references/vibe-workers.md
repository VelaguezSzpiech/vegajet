# Nano workers through Vibe CLI

Use this path for **1–4 interactive Nano workers** in every harness. It uses the
real Vibe CLI and the native Nano-Vibe Fast protocol; `pi-nano` and `pi-swarm`
are no longer the default for new Nano subagents. For **5–10 parallel batches**,
keep the existing `nano-delegate` golden ten-slot path below. Status and legacy
HTTP work also remain on `nano-delegate`.

## Start the matching server

In a persistent terminal, after checking `gpuq status` and authorization:

```bash
export PATH="$HOME/.local/bin:$PATH"
nano-vibe-fast
```

In another terminal:

```bash
nano-delegate --status --wait 300
```

`nano-vibe-worker` queries `GET /v1/models` on the **exact configured loopback
URL** before every launch. It requires the matching model/profile, four independent
Fast lanes, original weights, the expected think-only Concise adapter with default
scale zero, and valid per-chat context limits. It requires **exactly Vibe
3.2.10** (unified store format minor 10); every other Vibe version is rejected.
The worker never starts a server or reserves GPUs. The **`nano-vibe-fast`
server launcher** uses the standard three-card, 175 W, 30-minute Fast lease. Stop
only your own server and confirm release with `gpuq explain --cards 0,1,2`.

For Fast Turbo, start `nano-vibe-fast-turbo` and use a fresh lane with a copied
`worker-config.toml` whose `X-Nano-Profile` is `fast-turbo`. Set
`NANO_VIBE_WORKER_CONFIG` to that copy before the lane's first launch. A real-Vibe
CLI/mock-provider wire run passed for `fast-turbo`; **live Fast Turbo on the GPU
was not tested in this hardening pass**. Turbo-Max, Concise, Heretic and other
variants are unsupported on the Vibe worker path; nonzero default Concise scale
and nonoriginal weights are refused during preflight. Use direct `nano-delegate`
with their explicit matching server and client selection instead.

## One lane

```bash
WORK=/srv/dev-bulk/nano-vibe-workers/review-42/lane-1
install -d -m 700 "$WORK"
cat > "$WORK/prompt.txt" <<'EOF'
Shared reference material goes first.

Question: identify the exact prerequisite or say none.
EOF
nano-vibe-worker "$WORK" "$WORK/prompt.txt" > "$WORK/answer.txt" 2> "$WORK/vibe.log"
```

The launcher:

- requires a non-symlinked, mode-700 `WORK` and rejects `.vibe`/.agents layers in
  `WORK` or any ancestor plus outside ancestor `AGENTS.md` files;
- creates `WORK/vibe-home/config.toml` from `references/worker-config.toml` once,
  revalidates its full policy on every launch, and hash-freezes the initial lane
  config so even valid-looking URL/profile/effort edits require a fresh `WORK`;
- allowlists Vibe-home contents: validated config, empty trust/project state,
  empty locks, history and validated runtime logs only. `.env*`, hooks, auth
  files, custom tools/prompts/skills/agents/plugins and unknown caches are
  rejected on first launch and resume. Private `HOME` and `AGENTS_HOME` must be
  empty;
- rejects symlinked and hardlinked lane/runtime files. Export pointers, status
  and helper bindings are written through a private temporary file, fsync and
  atomic rename so a hardlinked outside inode is never truncated or chmodded;
- records `.nano-vibe-worker-session.json` with exactly `session_id`,
  `config_sha256` and `effort` (`low`, `high` or `max`) after a successful
  export. The export, binding and sole validated session directory must agree,
  including the originally requested effort. Preexisting unbound configs/
  sessions, multiple sessions and identity mismatches are rejected before Vibe
  starts;
- re-reads and reparses the exact post-run config, revalidates its full policy,
  and requires its path, regular-file identity and SHA-256 to match the frozen
  pre-run config before validating the export or advancing any pointer;
- validates resume metadata, capability chunks and the exact generation selected
  by `CURRENT`, including raw newline-terminated canonical JSON and SHA-256
  links. Every sealed projection chunk referenced by `CURRENT` must have a
  content-derived `history-index/<64-lowercase-hex>.json` file. An index whose
  digest is absent from `CURRENT`'s projection-state chunks is an orphan and is
  rejected; retained non-`CURRENT` generations do not license an otherwise
  unreferenced index. Missing, unsealed, hash-mismatched or row-altered indexes
  are also rejected. Nonfinite and oversized canonical numbers become controlled
  errors. Only `CURRENT` and its
  referenced generation/chunks/indexes/journal are validated; retained
  non-`CURRENT` generations are not replayed. A nonempty `CURRENT` recovery
  journal, pending actions, extra capabilities, changed instructions or unsafe
  optional replay fields require a fresh `WORK`;
- copies each prompt into `WORK/prompts/` and gives Vibe a unique export directory
  under `WORK/exports/`;
- updates `WORK/latest-export.txt` only after a successful run whose regular
  `export.json` matches the complete pinned effective-export reference, returns
  to the same validated session state, and confirms the helper session binding;
  `WORK/last-status.json` records success, failure, timeout and export errors;
- uses a minimal environment whitelist with private `HOME`/`TMPDIR`/`AGENTS_HOME`,
  explicit safe `VIBE_*` values, no parent credentials, proxies or overrides, and
  no OS-keyring lookups;
- rejects `.env*` prompt/config/runtime paths, including symlinks resolving to
  them. Prompt files must be regular and non-hardlinked, so an outside-`WORK`
  inode cannot bypass that prohibition through a hardlink; locks the lane
  against concurrent use;
- gives Vibe `stdin=DEVNULL` and a detached process group, records signals received
  during spawn, forwards INT/TERM/HUP, and kills the group after the time limit
  plus a 30-second default grace period.

An alternate config may change only the numeric loopback HTTP URL (including its
port), the `X-Nano-Profile` value (`fast` or `fast-turbo`), and the model's default
thinking level. Every other worker-TOML safety value and table shape is fixed by
the launcher. Weakened alternate files are rejected before Vibe starts.
`NANO_VIBE_WORKER_CONFIG` is read only when the lane config does not yet exist.
After that first launch, `.nano-vibe-worker-config.sha256` freezes the exact config;
any later edit, including an allowed-looking URL/profile/effort change, is rejected.
Every preexisting config without this binding, and every unbound session, must be
recreated with a fresh `WORK` rather than adopted.

For a follow-up, reuse the **same** `WORK` with a new prompt file. The launcher
requires the helper-owned session binding and exactly one matching validated
session, then uses Vibe's `--continue` and keeps the original model and effort. It ignores
`NANO_VIBE_THINKING` on resume, even if the supplied value is invalid:

```bash
nano-vibe-worker "$WORK" "$WORK/follow-up.txt" > "$WORK/answer-2.txt" 2> "$WORK/vibe-2.log"
```

Use a fresh `WORK` for an independent task or to change model/profile/effort.
Only a successful export creates the helper binding used for resume. If a failed
first run created a Vibe session, or ended without the required export, do not
retry it in the same `WORK`: use a fresh `WORK`, even when the old lane contains
a session. Older lanes without the three-field session/config/effort binding
also require a fresh `WORK`. Do not run two launchers against one lane
concurrently; the lock rejects it.

Optional settings are `NANO_VIBE_THINKING=low|high|max` on a new session,
`NANO_VIBE_MAX_TURNS` (assistant turns, default 4), `NANO_VIBE_TIME_LIMIT`
(seconds, default 300), and `NANO_VIBE_WATCHDOG_GRACE` (seconds after that limit,
default 30). These are not the same units as `nano-delegate`'s generation-token
`--max-tokens`; the worker model config caps output at 16,384 tokens.
`NANO_VIBE_CLI` selects an alternate Vibe executable for testing or another
installation; it must report exactly version 3.2.10.

## Two to four lanes

Prepare each prompt with identical reference text first and its distinct question
last. Count every active main session and subagent against the Fast server's four
chats; reduce the batch when other Vibe work is active.

```bash
ROOT=/srv/dev-bulk/nano-vibe-workers/review-42
install -d -m 700 "$ROOT"
declare -a pids
for lane in 1 2 3 4; do
  WORK="$ROOT/lane-$lane"
  install -d -m 700 "$WORK"
  cp "$ROOT/prompts/lane-$lane.txt" "$WORK/prompt.txt"
  nano-vibe-worker "$WORK" "$WORK/prompt.txt" > "$WORK/answer.txt" 2> "$WORK/vibe.log" &
  pids[$lane]=$!
done
failed=0
for lane in 1 2 3 4; do
  if ! wait "${pids[$lane]}"; then failed=1; fi
done
echo "worker failures: $failed"
```

The template's 1,048,576-position model value is a ceiling, not a guarantee at
four concurrent chats. Fast advertises 1,048,576 positions at one or two chats,
524,288 at three and 262,144 at four. The worker does not count other active
chats; the parent must budget prompt, history, reasoning and output against the
applicable limit. The server still admits/clamps actual capacity. Check every
`answer.txt`, `vibe.log`, `last-status.json` and export for empty or truncated
replies. Exit 1 from one lane does not erase other lanes' results. Retry only
failed lanes with their original prompt. Reuse the same `WORK` only when a
helper-bound successful session is being continued; a session-creating failed
first run or missing-export first run requires a fresh `WORK`.

## Five to ten lanes: existing direct delegate path

This is deliberately **not** a Pi command and not a native Vibe-tool profile.
Use the golden ten-slot server and direct JSON batches when that capacity is
required:

```bash
nano-delegate --batch --session review-42 --context README.md <<'JSON'
{"tasks":[{"lane":1,"prompt":"Quote contradictions or say none."},{"lane":2,"prompt":"Identify an unmentioned prerequisite or say none."}]}
JSON
```

For five or more workers, use `nano-swarm` for golden Q8 or `nano-swarm-turbo`
for golden INT8, with the matching client selection and no Fast profile flag.
Explicit staged tiers keep their documented `--profile` selection. See
`profiles.md` and the legacy [operating guide](/srv/dev-bulk/builds/m5n/SWARM.md)
for direct-delegate resuming, API details and troubleshooting.

## Isolation and tool-enabled work

Workers receive the supplied prompt and may read only parent-placed material
inside their isolated `WORK` (plus their own lane config/history). **`WORK` must
contain only material approved for that worker.** Outside-workdir reads are
denied. The parent handles outside files, commands, edits, verification and
synthesis. Treat worker text as untrusted advice.

The default worker template denies outside-workdir access, Bash, writes, edits,
web search/fetch and auto-approval. It disables connectors, MCP, background
processes, subagents, project context, system trust-store loading, shared/target
runtimes, remote experiments, catalog discovery, telemetry and update checks. Only
Nano is selectable. Unused built-in chat providers are pinned to
`http://127.0.0.1:9/v1` with empty credentials and headers; transcription/TTS
routes are similarly pinned to loopback port 9, voice/narrator are off, and all
utility completions use the active Nano model. The complete effective export is
compared with `references/worker-effective-export.json`, including every tool,
provider, model route and sandbox field. The OS sandbox blocks external network
and allows localhost only for the loopback provider. Core tool **schemas** can
still be visible in the unified harness; execution policy, not schema hiding, is
the enforcement mechanism. Outer `run_typescript` computation can run, but
indirect Bash/write/edit calls return structured `tool_denied` errors. In the
pinned Vibe version the indirect namespace inventory is exactly four
`file_system` functions plus `self.sleep`; process, subagent, client and web
namespaces are absent. Do not claim unknown core-tool never-rules exist, and
never work around a denial.

Real-Vibe/mock-provider probes verified actual generation-backed session resume,
helper session/config/effort identity, persisted-hook rejection, direct
outside/regular-file and symlink read denial, a successful parent-approved inside
read, direct and indirect Bash/write/edit denial with structured errors, exact
tool/namespace allowlists, runtime hardlink and atomic-write canaries,
rehashed runtime/Unicode/reformatting/raw-hash
tamper rejection, nonempty recovery-journal rejection, complete effective-policy
export comparisons, credential and keyring isolation, and no approval prompt under
a controlling pty. The expanded probe has 56 checks. Its long-history case sent a
70,020-byte answer, resumed it in a second request, recovered the full answer,
produced distinct exports and validated the sealed content-derived history index.
A separate real-Vibe/mock wire run passed for Fast Turbo. These were offline tests,
not a live model or GPU test; gzip chunks and store minor 11 were not exercised.

For explicitly authorized **tool-enabled** Nano subagents, use the interactive
real `~/.vibe` configuration and its `nano` subagent profile instead of this
text-only worker template. Do not disable the worker safeguards merely to make a
prompt succeed.

## Offline checks

```bash
PYTHONPYCACHEPREFIX=/srv/dev-bulk/nano-vibe/pycache \
python3 -B -m unittest discover \
  -s $HOME/.agents/skills/nano-swarm/tests -p 'test_*.py' -v

NANO_VIBE_E2E_ROOT=/srv/dev-bulk/nano-vibe/worker-check-new \
NANO_VIBE_E2E_PORT=0 \
PYTHONPYCACHEPREFIX=/srv/dev-bulk/nano-vibe/pycache \
python3 -B $HOME/.agents/skills/nano-swarm/tests/real_vibe_worker_probe.py
```

The 53 unit tests use mock executables and a loopback status server; they need no
GPU and include prompt-hardlink, post-run config identity, exact effort binding,
failed-first-run, history-index/orphan-index and malformed/nonfinite-number
regressions. The second command uses the real helper and real Vibe CLI with a mock
HTTP provider; its evidence root must not already exist. Its 56 checks cover
generation-backed resume and three-field session binding, long-history index
validation and full answer recovery, startup-layer and tamper rejection, every
direct/indirect denial, exact namespace and complete effective-policy allowlists,
runtime hardlinks, credential isolation, controlling-pty behavior and the Fast
Turbo mock wire format without starting a model server.
