cd /srv/dev-bulk/builds/m5n/final5/work/audit
env HOME=$HOME timeout 3000 $HOME/.local/bin/pi -p --no-session --provider openai-codex --model gpt-6.3-astra --thinking high "$(cat prompt.txt)" > audit3.md 2> audit3.err; echo "rc=$?"; cat audit3.md; tail -3 audit3.err
