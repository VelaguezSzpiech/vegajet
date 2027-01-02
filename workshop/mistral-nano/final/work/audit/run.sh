cd /srv/dev-bulk/builds/m5n/final/work/audit
env HOME=$HOME timeout 3000 $HOME/.local/bin/pi -p --no-session --provider openai-codex --model gpt-6.3-astra --thinking high "$(cat prompt.txt)" > audit1.md 2> audit1.err; echo "rc=$?"; tail -60 audit1.md; tail -3 audit1.err
