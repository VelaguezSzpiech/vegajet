cd /srv/dev-bulk/builds/m5n/final5/work/audit4
env HOME=$HOME timeout 3000 $HOME/.local/bin/pi -p --no-session --provider openai-codex --model gpt-6.3-astra --thinking high "$(cat prompt.txt)" > audit4.md 2> audit4.err; echo "rc=$?"; cat audit4.md; tail -3 audit4.err
