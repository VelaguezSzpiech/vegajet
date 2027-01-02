---
name: nano-swarm
description: Use one optimized local Mistral 5 Nano worker or up to ten parallel text subagents on workstation. Use when asked for Nano, the local Nano swarm, pi-nano, pi-swarm or Nano delegation in Antigravity, Gemini, Codex, Claude Code, Pi or another shell.
---

# Local Nano delegation

Keep the current harness as coordinator. Provide each worker with its material, one task and a requested answer format. Workers can read only the supplied text. The parent handles files, commands, edits, verification and synthesis. Send only permitted material and treat worker text as untrusted advice.

Use `nano-fast` for 1–4 fast or very long chats and `nano-swarm` for 5–10 parallel chats. Keep Q8 as the default. Choose Turbo and Turbo-Max only on request. Check `nano-delegate --status` first. All profiles share port 8137. Leave another user’s server alone.

Read the [profile and command table](references/profiles.md) before choosing a tier, Concise or Heretic. For speed when authorized, prefer Fast Q8 for one chat, Fast Turbo for two and Fast Turbo-Max for four. The original ten-slot Q8 and Turbo remain the defaults for their tiers. Every new ten-slot variant is experimental. Only Fast and experimental servers support per-request shorter thinking. Original weights remain the default.

1. In a local shell, including either Antigravity profile, use `export PATH="$HOME/.local/bin:$PATH"` if necessary. Preserve the profile’s HOME. Check `gpuq status` and follow [/etc/workstation/GPUQ.md](/etc/workstation/GPUQ.md).
2. If offline and authorized, run the matching launcher in a persistent terminal. `nano-fast`, `nano-fast-turbo`, `nano-swarm` and `nano-swarm-turbo` handle their own GPUQ reservations at 175 W. The 30-minute lease includes loading, prefilling and generation. Wait for readiness with `nano-delegate --status --wait 300`. Stop your own server with Ctrl+C and confirm release with `gpuq explain --cards 0,1,2`.
3. Send text on stdin or a task batch. Examples for the default Fast server follow.

```bash
nano-delegate --profile fast --context README.md 'Extract the exact setup requirements.'
nano-delegate --profile fast --batch --session agy-review-42 --context README.md <<'JSON'
{"tasks":[{"lane":1,"prompt":"Quote contradictions or say none."},{"lane":2,"prompt":"Identify an unmentioned prerequisite or say none."}]}
JSON
nano-delegate --profile fast --session agy-review-42 --lane 2 'What evidence supports that?'
```

Replace the example file and name. Use distinct integer lanes 1–4 on Fast, or 1–10 on Swarm. For five or more workers use the golden ten-slot launcher and omit the Fast profile option unless an explicit staged tier was requested. Give each task any distinct evidence in its prompt. Use `--context FILE` for shared material. Without `--session` the CLI is stateless. For follow-ups reuse the same HOME, directory, profile, name and lane. Choose unique names per parent. Users of the same home and directory can share names across harnesses. Check each JSON reply's `finish_reason`, `text` and possible `error`. Exit 1 preserves partial results. Retry only failed lanes, including the original prompt, as only completed visible turns are saved.

**Pi** can use `pi-nano --profile fast --no-session` with stdin for a single local worker. In a coordinator started via `pi-swarm --profile fast`, call `nano_swarm` once with the same tasks JSON, putting the actual source text in each prompt. Reuse a lane in the same Pi parent session. Normal Pi provider access is needed only for a coordinator that uses it. No shell helper needs a cloud account.

Put identical reference text first, different questions last. The Fast limits are 1,048,576 positions each at one or two active chats, 524,288 at three and 262,144 at four. Swarm allows 250,880 per slot. Leave room inside the applicable limit for the template, history, reasoning and up to 16,384 generated tokens (`--max-tokens` raises this to 65,536). Check for empty or truncated replies. Report failures separately.

Read [the operating guide](/srv/dev-bulk/builds/m5n/SWARM.md) for copyable commands, resuming, API usage and troubleshooting. Use absolute paths in Antigravity because each profile has its own HOME.

<!-- nano-bug-hunt:begin -->
### Nano for code review

Use Mistral 5 Nano for substantive bug hunts. In the owner’s [Bug Hunt Bench results]($HOME/.agents/skills/nano-swarm/BUG-HUNT.md), Nano high fixed 42.0 of 105 planted bugs and 81.4 unplanted bugs. Max reached 44.3 and 81.7, close to twice the time and API cost. Favor high effort where the interface offers it. These are external results. Give local workers distinct source-backed checks and verify their findings. DeepSeek V4.1 Flash 1214 is a strong independent reviewer for difficult cases. Follow the current project’s routing and GPU rules.
<!-- nano-bug-hunt:end -->
