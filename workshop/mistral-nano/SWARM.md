# Using Mistral 5 Nano on workstation

**Use `nano-fast` for 1–4 fast or very long chats and `nano-swarm` for 5–10 parallel chats. Choose Q8 or standard Turbo for the task. Reuse a compatible warm profile when practical. Direct Nano defaults to Q8 and nano-loop defaults to Turbo. Honor explicit settings.** Keep Antigravity, Pi, Codex, Claude Code or your other harness in charge. The parent chooses the material, runs commands, decides which findings hold up, and edits and tests. Nano sees text you send. It cannot open a path, run a test, browse or change the checkout.

## Start here in Antigravity

In a new `agy` or `agy1` session, type **`/nano-swarm`**, select the skill and describe your task. The slash command loads the instructions. The skill applies to Fast and the ten-slot Swarm. The launcher selects the server. Both CLI profiles showed the skill in autocomplete on this workstation.

For Antigravity Desktop, an existing session or any other local parent, paste the following and adapt the review request. Use the same approach if the skill list has not refreshed.

> Use the nano-swarm skill. If it is missing, read /srv/dev-bulk/builds/m5n/SWARM.md. Keep this session as coordinator. Check the local Q8 server, reuse it if ready, or start it once in a persistent terminal if the cards are available. Use nano-delegate --profile fast --batch with three parallel workers on the same diff. Give lane 1 correctness, lane 2 missing tests and lane 3 compatibility. Request file and line evidence. Check each claim in the checkout, run relevant tests and summarize confirmed findings. Do not edit files yet.

For one worker, say “Use one local Nano helper to summarize the failing test log I provide. Verify the diagnosis against the code.” For follow-ups, ask the coordinator to keep a unique named session and reuse the lane. An already open conversation can read the guide by the absolute path above. A new conversation can discover it in the shared rules. No provider switch or cloud worker is required.

For ten, say “Use ten local Nano workers in one batch. Divide the failing tests by module, give each worker the relevant logs and implementation, then check their conclusions locally. Report any empty or clipped replies separately.” Pick the number of workers to match independent pieces of work. Ten identical prompts usually produce redundant answers.

## Start once, then send work

1. **Check from a local terminal.** Run `nano-delegate --status` and `gpuq status`. If status shows the right profile, go straight to step 3. If a Nano job is already loading, wait for it. Never interrupt another session's job.
2. **If offline**, follow [GPUQ](/etc/workstation/GPUQ.md). In a terminal that stays open run `nano-fast` for the example below, or the appropriate launcher in the table. It checks its manifest, explains the queue, reserves all three cards at 175 W and verifies the grant. It may take minutes to load. Wait for the expected profile and slot count. No outer GPUQ wrapper, extra launch flags or tuning are needed.
3. **In a second terminal or a harness shell** run the following. The first command only polls readiness. Neither command starts a server.

```bash
nano-delegate --status --wait 300
nano-delegate --profile fast 'Give one example of a race condition in two sentences.'
```

The **30-minute runtime budget** includes model loading. Keep the terminal attached. Press Ctrl+C there when your own work is done. Both Ctrl+C and the runtime limit request a graceful stop. A job can outlive its terminal, so check `gpuq status` and `gpuq ledger` for release before restarting. To resume later, start the same profile and use the same named session. Replaying a transcript can require a cold read.

| Want | Start one server | Send one task | Send several |
|---|---|---|---|
| Fast Q8 for 1–4 | `nano-fast` | `nano-delegate --profile fast '…'` | `nano-delegate --profile fast --batch` |
| Fast Turbo for 1–4 | `nano-fast-turbo` | `nano-delegate --profile fast-turbo '…'` | `nano-delegate --profile fast-turbo --batch` |
| Fast Turbo-Max, opt-in for 4 | `nano-fast-turbo-max` | `nano-delegate --profile fast-turbo-max '…'` | `nano-delegate --profile fast-turbo-max --batch` |
| Swarm Q8 for 5–10 | `nano-swarm` | `nano-delegate '…'` | `nano-delegate --batch` |
| Swarm Turbo for 5–10 | `nano-swarm-turbo` | `nano-delegate --turbo '…'` | `nano-delegate --turbo --batch` |
| Pi on Swarm | Use either Swarm launcher | `pi-nano --long --no-session` with stdin | `pi-swarm`, then call `nano_swarm` |

All profiles use `127.0.0.1:8137`. Run **only one**. Turbo can change the answer. Default to Q8 unless explicitly choosing Turbo. `nano-delegate --status` shows the running profile. Without a profile or `--turbo`, the delegate expects golden ten-slot Q8. Unpinned Pi accepts either golden service. Pin the profile and weights explicitly for Fast and staged services. HTTP callers should always check the resident model first. Keep different Pi histories for each. The command name selects the server, so preserve the Turbo symlink name. Plain `nano` is the text editor. Older `nano serve`, `nano swarm` and short-profile instructions do not select this release.

If a GUI has a short PATH, use `/srv/dev-bulk/builds/m5n/nano-delegate` and `/srv/dev-bulk/builds/m5n/nano-swarm`. The Fast launchers are under `$HOME/.local/bin`. If the GUI cannot find `pi`, run `export PATH="$(getent passwd "$(id -u)" | cut -d: -f6)/.local/bin:$PATH"` in the same shell. Keep the existing HOME, especially for `agy` and `agy1`.

## Choosing the resident profile

Choose Fast Q8 for one chat. When the matching tradeoff is requested, Fast Turbo is fastest overall in the two-chat short tests. At four chats the opt-in Turbo-Max path uses INT8 exchange and prunes up to 10% of the selected router mass per token, rescaling the remaining weights. It changes the target. Choosing a profile pins its precision for the full request, even when other workers arrive or leave.

For 5–10 chats `nano-swarm` and `nano-swarm-turbo` remain the golden defaults. `nano-swarm-golden` selects the original Q8 program. Staged replacements lost overall visible speed at 250K. Test them only by explicit request. See [the full command table]($HOME/.agents/skills/nano-swarm/references/profiles.md).

| Experimental server | Client options for nano-delegate, pi-nano or pi-swarm |
|---|---|
| `nano-swarm-stage` | `--profile swarm-stage` |
| `nano-swarm-stage-turbo` | `--profile swarm-stage-turbo` |
| `nano-swarm-turbo-max` | `--profile swarm-turbo-max` |

### Concise and alternative weights

Fast and experimental servers load the rdsm adapter once. The normal scale is zero. `nano-delegate --profile fast-concise 'Review this code.'` uses scale 0.85 on a running `fast` server. Add `--concise-scale 0` to restore base behavior on that request. The same flags work with Pi. A launcher ending in `-concise` sets 0.85 as the service default. Set `NANO_CONCISE_SCALE` before launch to override it with a value between zero and one. Explicit numeric requests have priority. Residuals apply only inside the thinking delimiters. This can shorten the wait for visible output and change the answer. Some tests still hit their output cap.

On the ten-slot side, `nano-swarm-concise`, `nano-swarm-turbo-concise` and `nano-swarm-turbo-max-concise` always select staged servers. Use `--profile swarm-concise`, `--profile swarm-turbo-concise` or `--profile swarm-turbo-max-concise`. The golden profiles have no adapter.

To load Heretic Q8 start a fresh Fast or staged lease with `--heretic`, then also pass `--heretic` on each client, for example `nano-delegate --profile fast --heretic 'Summarize this text.'`. The launcher verifies the file before requesting GPUs. Weights and caches are isolated. Preloads of the original fixture are incompatible with Heretic. Do not extrapolate quality or throughput tests from the original weights.

Fast and staged HTTP clients should pin `nano_profile` and `nano_weights` (`original` or `heretic`), and can supply numeric `concise_scale` for one request. The model endpoint advertises the resident profile, weights and adapter default. Keep the same profile when resuming.

## Fast chats and long documents

Fast has four private slots. `GET /v1/models` advertises the limits in `context_limits`. They include the full template, earlier messages, reasoning and output.

| Active chats | Positions per chat |
| --- | ---: |
| 1 or 2 | 1,048,576 |
| 3 | 524,288 |
| 4 | 262,144 |

An existing chat keeps its reservation, even when a new one arrives. Each chat above 524,288 occupies two adjacent slots. Wait for space on HTTP 503. A cold read of nearly a million tokens can take most of the 30-minute lease. Check the launch terminal for the estimate. The server refuses requests that cannot fit. Use a fresh lease, fewer tokens or an exact cached prefix. Each Fast profile has separate session storage under `/srv/ai/work/nano-fast/sessions-<profile>-<weights>`.

Use the same commands in an `agy` or `agy1` shell, Codex, Claude Code, `dsh` or `prime-agent`. Gemini has no installed CLI here. Use the local shell route. Keep the parent in its current profile.

```bash
export PATH="$HOME/.local/bin:$PATH"
nano-delegate --status
nano-delegate --profile fast --batch <<'JSON'
{"tasks":[{"lane":1,"prompt":"What is 17 plus 2? Give digits only."},{"lane":2,"prompt":"What is 18 plus 2? Give digits only."}]}
JSON
printf '%s\n' 'What is 17 plus 2? Give digits only.' | pi-nano --profile fast --no-session
pi-swarm --profile fast
```

In Pi call `nano_swarm` with the same JSON task list. To use Fast Turbo, start `nano-fast-turbo` and replace `--profile fast` with `--profile fast-turbo`. Fast keeps the original 16,384-token response allowance and the optional 65,536 ceiling in the client. A visible reply after capped thinking uses the existing recovery path. Old named histories remain separate by profile. HTTP callers should pass the matching `nano_profile` in the body.

<!-- nano-bug-hunt:begin -->
### Nano for code review

Use Mistral 5 Nano for substantive bug hunts. In the owner’s [Bug Hunt Bench results]($HOME/.agents/skills/nano-swarm/BUG-HUNT.md), Nano high fixed 42.0 of 105 planted bugs and 81.4 unplanted bugs. Max reached 44.3 and 81.7, close to twice the time and API cost. Favor high effort where the interface offers it. These are external results. Give local workers distinct source-backed checks and verify their findings. DeepSeek V4.1 Flash 1214 is a strong independent reviewer for difficult cases. Follow the current project’s routing and GPU rules.
<!-- nano-bug-hunt:end -->

## Swarm examples for the original ten-slot server

The remaining examples keep their original commands and session layout. For Fast, add `--profile fast` to each client command before other options and use at most four distinct lanes. The Fast limits above replace the Swarm slot limit.

### One helper, with or without memory

The shell client goes directly to the local HTTP service and uses no Pi account. A plain invocation saves no client transcript. To read a file, give the command the file as context. The worker receives its contents.

```bash
nano-delegate --context README.md 'List the setup steps and quote each prerequisite.'
git diff --no-ext-diff HEAD | nano-delegate --context - 'Identify one regression and cite the hunk.'
```

Use stdin for long, sensitive or literal input. Command arguments may appear in shell history and process lists. A quoted here-document leaves dollar signs, backticks and newlines alone. For a positional question beginning with a hyphen, put `--` before the question.

```bash
nano-delegate --session agy-orders-42 <<'TEXT'
Our retry policy allows 3 retries with delays of 1, 2 and 4 seconds.
How much time is spent waiting, excluding the attempts?
TEXT
nano-delegate --session agy-orders-42 'How many attempts does that permit including the initial attempt?'
```

## Parallel subagents from any local shell

Use one batch containing 1–10 distinct integer lanes from 1 through 10. Only `lane` and `prompt` belong in each task. Put common material in `--context FILE` once. It is prepended to each prompt in that call. A filename inside a prompt alone gives the worker no content.

```bash
nano-delegate --batch --session agy-review-42 --context README.md <<'JSON'
{"tasks":[
  {"lane":1,"prompt":"Identify contradictory instructions. Quote the lines."},
  {"lane":2,"prompt":"Which prerequisites are assumed? Cite the relevant section."},
  {"lane":3,"prompt":"Propose a minimal smoke test based on this guide."}
]}
JSON
```

The CLI returns one JSON object with `profile` and ordered `replies`. For ten, add tasks with lanes 4–10 or split the work programmatically. Here is a runnable ten-worker example from a checkout with a README.

```bash
python3 - <<'PY' | nano-delegate --batch --session codex-review-17 --context README.md
import json
topics = ["setup", "dependencies", "flags", "examples", "testing", "security",
          "paths", "version claims", "troubleshooting", "cleanup"]
print(json.dumps({"tasks": [
    {"lane": n, "prompt": f"Review {topic}. Quote one questionable claim or say no finding."}
    for n, topic in enumerate(topics, 1)]}))
PY
```

Follow up on one lane from the first batch. Omit the material already in that history.

```bash
nano-delegate --session agy-review-42 --lane 2 'Which missing prerequisite would block a first run?'
```

- **Session identity** is HOME, current directory, Q8 or Turbo, session name and lane. Lane 1 is the single-task default. Two parents sharing all five share history. Pick a fresh task-specific name per parent. A second writer to an active lane is refused. Lanes are conversations, GPU slots are assigned dynamically.
- **Retention** is opt-in. The direct client stores prompts and complete visible answers under `~/.local/state/nano-delegate/<hash>/<lane>.json` with private permissions. Treat these as sensitive. Successful lanes commit independently. Transport errors, empty replies and length stops leave the previous good state intact. Retry only the affected tasks with their original material. A new name starts fresh.
- **Input** for `--batch` is JSON on stdin. Use a file for shared context. For separate evidence per worker, build prompts with `json.dumps` including that evidence. Never interpolate untrusted text into shell syntax. Omit secrets and avoid sending an entire working tree.
- **Output** for a single task is visible text, or use `--json` for the batch response shape. Check `finish_reason`, `error`, `usage.prompt_tokens_details.cached_tokens` and `timings.prefill_ms`. Exit 0 means every requested answer finished with visible text. Exit 1 means a lane failed, was empty or was clipped, or a requested Turbo status check found Q8. Inspect any usable partial text. Exit 2 means invalid input, a readiness failure or a profile mismatch before dispatch.
- **Trust** worker suggestions as leads. The coordinator should check evidence and run tests. Never execute generated text as commands. The local service stays on this host. A remote parent model may receive context and worker replies through its own tools. For local-only material, use a local terminal directly and keep the output local.

## Pi, including the native subagent tool

To let Pi plan and delegate, start `pi-swarm` in the project. Its coordinator keeps the usual Pi model, account, tools and permissions. Ask it to read the material, then call **`nano_swarm`** once with independent tasks. The server command has a hyphen, the Pi tool has an underscore. Example prompt for the coordinator:

> Read README.md and use nano_swarm with two lanes. Put the README text in both prompts, then ask lane 1 to find a setup gap and lane 2 to design a smoke test. Return only findings you can verify.

The Pi tool arguments look like this. The task text is self-contained.

```json
{"tasks":[{"lane":1,"prompt":"Spec says 2 retries. How many total attempts?"},{"lane":2,"prompt":"Spec says 2 retries. Give a boundary test for this."}]}
```

Pi starts up to ten local `pi-nano --long` clients in parallel. Reuse a lane number in the **same parent session** for follow-ups. Its files live in `~/.pi/nano-long/workers/<parent-hash>/<lane>.jsonl`. The key uses the parent session file path, falling back to the session ID. Resume that same Pi parent for continuity. Reusing an old file path for a different parent can reopen the old workers. For an existing plain Pi session use the shell client, or start a fresh `pi-swarm` for the native tool.

For **one local Pi assistant**, or when the usual Pi coordinator provider is unavailable, skip the coordinator. Keep `--long` first. The worker has no tools, extensions other than the Nano budget adapter, project instructions, MCP or automatic compaction. These two alternatives show a disposable request and a saved conversation.

```bash
printf '%s\n' 'Explain why retries need a limit.' | pi-nano --long --no-session
umask 077
D="$HOME/.pi/nano-long/manual"
mkdir -p "$D"
printf '%s\n' 'Remember that Project Finch allows two retries. Acknowledge.' | pi-nano --long --session "$D/finch-q8.jsonl"
printf '%s\n' 'How many retries does Finch allow?' | pi-nano --long --session "$D/finch-q8.jsonl"
```

Pi sessions and `nano-delegate` sessions have separate formats. Pi may retain an output-limited assistant turn and label the partial text. A thinking-only turn can have no visible answer. Do not treat either as completed work. If the context is full, start a new conversation with a shorter summary and the relevant evidence.

## Which harness is in charge?

| Parent | How to delegate on this machine |
|---|---|
| Antigravity desktop, AGY profile, `agy`, `agy1`, `agy-plain` | Paste the first prompt. The main and two isolated profiles link `.gemini/config/AGENTS.md` and `.gemini/config/skills` to the workstation rules. Use the absolute command path if needed. |
| Codex | Ask for the `nano-swarm` skill in a local workspace. Use the shell commands above from that workspace. |
| Pi | `pi-swarm` adds the native `nano_swarm` tool to that coordinator. Plain Pi can use `nano-delegate` through its shell. |
| Claude Code | Ask for the `nano-swarm` skill, or ask Bash to run the batch. The shared rules are included from `CLAUDE.md`. |
| Gemini | In a local shell-enabled session, ask it to read the guide path and use `nano-delegate`. The host has Gemini Desktop and the shared `GEMINI.md`. A standalone `gemini` CLI is not required. |
| OpenCode, Mistral Vibe, Oh My Pi (`omp`), Hermes, DeepSeek Harness (`dsh`), Prime Agent, VS Code or Copilot agent | Use the same literal prompt and commands with the parent’s local terminal tool. No Pi coordinator is required. |
| Any other local harness | Run the CLI with stdin or use the loopback HTTP contract below. A web chat, remote machine or isolated container has its own localhost. Without access to this host, run the command in a host terminal and share only permitted results. |

Only Pi's extension supplies the native tool described above. The other integrations use the parent’s existing local shell permissions. This setup changes no parent provider, approval policy or API key. It enables delegation on request, with no background server or automatic fan-out.

## Direct HTTP for custom harnesses

This is a local subset of Chat Completions. Check `GET /v1/models` for `id`, `context_length`, `lanes`, `independent` and `profile`. The optional `nano_profile` field on a completion checks that the server still matches your choice. Keep the service on loopback. No key is required. Browser-origin requests are refused.

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8137/v1/models
curl --noproxy '*' -fsS http://127.0.0.1:8137/v1/chat/completions \
  -H 'Content-Type: application/json' --data-binary @- <<'JSON' |
{"model":"mistral-5-nano","nano_profile":"q8","reasoning_effort":"low","max_completion_tokens":16384,
 "messages":[{"role":"user","content":"[quote removed]"}]}
JSON
jq '.choices[0] | {text: .message.content, finish_reason}'
```

Put optional system or developer instructions first, then alternate user and assistant messages ending in a user question. Resend the history for each follow-up. Send up to ten independent HTTP requests concurrently for the swarm. Each JSON body is limited to 16 MiB. Streaming returns the completed answer in one event. Use only visible `message.content` in reports and follow-ups. The coordinator handles tools and file access.

## Swarm context, speed and recovery

- Each worker gets **250,880 total positions**, including template, history, input, reasoning and answer. The default generation allowance is 16,384 tokens (`--max-tokens`, up to 65,536), so for all of it the encoded prompt must be at most **234,496**. If a reply hits the limit while still reasoning, `nano-delegate` sends the unfinished reasoning back once and asks for the answer. Such replies carry `thinking_capped` in JSON. A 250,000-token encoded prompt leaves 880. Budget extra space for follow-ups. `--max-tokens` includes reasoning and the server clamps to remaining space. Tiny limits can yield no visible text.
- The production launchers already select K8V4, ten independent slots, exact prefix reuse, wide verification, gated speculation up to two, the 65,536-entry draft map, 128-token draft attention and interleaved 32-row reads. Keep 175 W, 1140 MHz memory, 30.2 GiB/card and 88/78 °C junction and 71/64 °C HBM guards. Do not change clocks, guards or prefill widths. Do not issue direct engine commands.
- Place common source text first and the distinct questions last. Keep history and formatting stable. A new long document can take minutes to read. A new session, edited prefix, eviction or restart can make the next read cold. Persistent client history does not guarantee a cache hit.
- [Release measurements and conditions](HANDOFF.md) cover ten active 250K sessions with a shared long prefix and different questions. Over six 256-token runs, median / slowest / visible median in tokens/s per chat were Q8 **89.05 / 87.61 / 14.84** and Turbo **93.30 / 92.25 / 16.84**. These figures exclude the initial read and do not predict single-worker speed. The 256-token budget is for measurement. Use the normal 16,384 ceiling for real answers.
- **Connection refused** usually means the server is absent, loading or past its lease. Check `gpuq status`, then `nano-delegate --status --wait 300` if loading. If the server is absent and no job is pending, start one. If another job holds the cards, respect the queue. An old port-8137 service can have the same model ID and context length. If an older server lacks profile metadata, its owner needs to restart it with the current launcher before using this client. Check the profile and ten slots before submitting.
- **Truncation or no visible text** calls for less input, a narrower task or more output room. **HTTP 400** calls for checking context size, alternating roles and the profile. **HTTP 503** calls for checking server health and reducing concurrent work. Do not repeatedly submit a failed whole batch.
- **Tool missing** in a parent usually means it was started without the Pi extension or has no local shell. Use the direct command when a local terminal is available. If Pi's usual provider is unavailable, `nano-delegate` and `pi-nano --long` can still run locally.
