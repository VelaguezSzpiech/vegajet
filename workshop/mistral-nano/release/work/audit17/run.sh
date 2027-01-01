cd /srv/dev-bulk/builds/m5n/release/work/audit17
nice -n 19 taskset -c 0-5 env HOME=$HOME PATH=/srv/dev-bulk/builds/m5n/release/work/audit17/bin:$PATH timeout 900 $HOME/.local/bin/pi -p --no-session --provider openai-codex --model gpt-6.3-astra --thinking high "$(cat prompt.txt)" > audit17.md 2> audit17.err; echo "rc=$?"; cat audit17.md; tail -3 audit17.err
