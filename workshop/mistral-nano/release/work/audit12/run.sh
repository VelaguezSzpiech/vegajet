cd /srv/dev-bulk/builds/m5n/release/work/audit12
nice -n 19 taskset -c 0-5 env HOME=$HOME timeout 3000 $HOME/.local/bin/pi -p --no-session --provider openai-codex --model gpt-6.3-astra --thinking high "$(cat prompt.txt)" > audit12.md 2> audit12.err; echo "rc=$?"; cat audit12.md; tail -3 audit12.err
