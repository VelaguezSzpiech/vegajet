cd /srv/dev-bulk/builds/m5n/release/work/audit15
nice -n 19 taskset -c 0-5 env HOME=$HOME PATH=/srv/dev-bulk/builds/m5n/release/work/audit15/bin:$PATH timeout 3000 $HOME/.local/bin/pi -p --no-session --provider openai-codex --model gpt-6.3-astra --thinking high "$(cat prompt.txt)" > audit15.md 2> audit15.err; echo "rc=$?"; cat audit15.md; tail -3 audit15.err
