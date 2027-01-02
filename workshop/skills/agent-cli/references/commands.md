# Headless CLI Agent Commands Reference

```bash
pi -p --no-session --model opencode-go/deepseek-v4.1-flash --thinking high "$(cat "$WORK/prompt.txt")" </dev/null > "$WORK/pi.log" 2>&1
# Read-only mode:
pi -p --no-session --tools read,grep,find,ls --model opencode-go/deepseek-v4.1-flash "$(cat "$WORK/prompt.txt")" </dev/null
```

## opencode (DeepSeek; max ~3 concurrent standalone workers)
```bash
cd "$WORK" && env HOME=$HOME $HOME/.opencode/bin/opencode run --auto --archived --standalone -m opencode/deepseek-v4.1-flash-free "$(cat "$WORK/prompt.txt")" </dev/null > "$WORK/opencode.log" 2>&1
```
Note: do not use `opencode` for strict read-only work (use `pi --tools read,grep,find,ls`). Never use `-fast` or "contributor" models on private code.

## agy (Gemini; `-p` goes last)
```bash
agy --model gemini-4-neon-medium --add-dir "$WORK" -p "$(cat "$WORK/prompt.txt")" > "$WORK/agy.log" 2>&1
```

## claude
```bash
env HOME=$HOME claude -p --model opus --effort medium --dangerously-skip-permissions "$(cat "$WORK/prompt.txt")" > "$WORK/opus.log" 2>&1
# Quota check:
env HOME=$HOME timeout 15 claude -p --model opus --effort medium "Reply OK" 2>&1 || true
```

## vibe / Nano (default for 1–4 local Nano workers)
```bash
# Dedicated per-lane Vibe home, server/profile check, revalidated ask policy and isolated workdir.
# Do not replace this with pi-nano/pi-swarm or the generic auto-approve command below.
install -d -m 700 "$WORK"
nano-vibe-worker "$WORK" "$WORK/prompt.txt" > "$WORK/answer.txt" 2> "$WORK/vibe.log"
# Reuse the same WORK for a follow-up; the launcher uses vibe --continue.
# For 5–10 direct batches, keep nano-delegate --batch with the golden ten-slot server.
```
See `../../nano-swarm/references/vibe-workers.md` for setup, Turbo, batching and safety.

## vibe (other explicitly authorized tasks; requires HOME, XDG_RUNTIME_DIR, DBUS_SESSION_BUS_ADDRESS)
```bash
env HOME=$HOME XDG_RUNTIME_DIR="/run/user/$(id -u)"[quote removed]"unix:path=/run/user/$(id -u)/bus"[quote removed]"$WORK" --prompt-file "$WORK/prompt.txt" > "$WORK/vibe.log" 2>&1
```
