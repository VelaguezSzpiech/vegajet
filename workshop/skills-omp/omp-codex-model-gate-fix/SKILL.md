---
name: omp-codex-model-gate-fix
---

# Fix OMP Codex model gating (model_not_found for new models)

## Symptom
OMP TUI/prompt fails with:
then falls back to `anthropic/...` and prints an answer anyway, so it can look like the model worked.

## Root cause
OMP's own Codex transport (pi-ai, bundled in
`~/.bun/install/global/node_modules/@oh-my-pi/pi-coding-agent/dist/cli.js`)
sends a hardcoded `version` header on
`POST https://chatgpt.com/backend-api/codex/responses`.
Source pin is `pi-catalog/src/wire/codex.ts` `CODEX_CLIENT_VERSION`; in the bundle it is
`ix="0.159.0"` (single occurrence). The ChatGPT backend gates newer models on that
client version, so every OMP provider (`service-codex`, `business-codex`,
`codex-private`) is rejected regardless of plan/quota, while `codex` CLI 0.167.2+
serves the same model on the same account.

Not the cause (each tested and ruled out):
- Account entitlement — the CLI served astra on the same account id.
- `PI_CODEX_RESPONSES_LITE=1` — astra still 400'd with the lite body shape.
- `OMP_CODEX_CLIENT_VERSION` — only changes the version advertised to
  `/codex/models` in `~/.omp/agent/extensions/codex-accounts.ts` (`fetchModels`),
  never the responses header. Default when unset is `0.155.1`.

## Fix
```bash
cd ~/.bun/install/global/node_modules/@oh-my-pi/pi-coding-agent
cp -a dist/cli.js dist/cli.js.bak-astra-$(date +%Y%m%d%H%M%S)
sed -i 's/ix="0\.159\.0",\$r/ix="0.172.0",$r/' dist/cli.js
rg -c 'ix="0\.172\.0"' dist/cli.js      # expect 1
rg -c 'ix="0\.159\.0"' dist/cli.js || echo clean
```
Same-length replacement, so file size/mtime-preserving `cp -a` backup stays valid.
Set discovery version consistently (optional but keeps `/models` in step):
```bash
printf 'OMP_CODEX_CLIENT_VERSION=0.172.0\n' > ~/.config/environment.d/omp-codex.conf
grep -q OMP_CODEX_CLIENT_VERSION ~/.bashrc || printf '\nexport OMP_CODEX_CLIENT_VERSION=0.172.0\n' >> ~/.bashrc
```
Upgrade the CLI installs so every Codex surface agrees:
`npm install -g @openai/codex@0.172.0` and `sudo npm install -g @openai/codex@0.172.0`.

## Verify (must not trust the printed answer)
Probe per provider with an isolated session dir and inspect the JSONL:
```bash
rm -rf /tmp/t-x && omp -p --model service-codex/gpt-6.2-astra --cwd /tmp --session-dir /tmp/t-x "Reply with exactly: OK"
grep -o '"model":"[^"]*"' /tmp/t-x/*.jsonl | sort | uniq -c
```
Pass = only `<provider>/gpt-6.2-astra` and `gpt-6.2-astra`; no `anthropic/...`, no
`model_change` with `resolvedModelIsFallback:true`. A `model_change` entry naming the
provider model with `resolvedModelIsFallback:false` is the normal role selection.
Repeat for `business-codex` and `codex-private`, plus a no-`--model` run for the
default role.

## Traps
- `omp -p --model <provider>/<model>:low` can report "Model not found" — the effort
  suffix is not a CLI model id; drop it or set effort in config.
- The agent answered via fallback in an earlier attempt; always check the JSONL.
- A `pi-coding-agent` upgrade rewrites `dist/cli.js` and silently reintroduces the
  400 — re-apply after every OMP upgrade.
- Already-running OMP sessions keep the old bundle; restart those TUIs.
