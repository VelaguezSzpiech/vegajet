cd /srv/dev-bulk/builds/m5n/batch/work/audit9
nice -n 19 env HOME=$HOME timeout 3000 $HOME/.local/bin/pi -p --no-session --provider openai-codex --model gpt-6.3-astra --thinking high "$(cat prompt.txt)" > audit9.md 2> audit9.err; echo "rc=$?"; cat audit9.md; tail -3 audit9.err
