cd /srv/dev-bulk/builds/m5n/final4/work/audit
env HOME=$HOME timeout 3000 $HOME/.local/bin/pi -p --no-session --provider openai-codex --model gpt-6.3-astra --thinking high "$(cat prompt.txt)" > audit2.md 2> audit2.err; echo "rc=$?"; wc -c audit2.md; tail -3 audit2.err
