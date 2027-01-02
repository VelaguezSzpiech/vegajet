cd /srv/dev-bulk/builds/m5n/release/work/audit16
nice -n 19 taskset -c 0-5 env HOME=$HOME PATH=/srv/dev-bulk/builds/m5n/release/work/audit16/bin:$PATH timeout 3000 $HOME/.local/bin/pi -p --no-session --provider openai-codex --model gpt-6.3-astra --thinking high "$(cat prompt.txt)" > audit16.md 2> audit16.err; echo "rc=$?"; cat audit16.md; tail -3 audit16.err
