cd /srv/dev-bulk/builds/m5n/release/work/audit14
nice -n 19 taskset -c 0-5 env HOME=$HOME PATH=/srv/dev-bulk/builds/m5n/release/work/audit14/bin:$PATH timeout 3000 $HOME/.local/bin/pi -p --no-session --provider openai-codex --model gpt-6.3-astra --thinking high "$(cat prompt.txt)" > audit14.md 2> audit14.err; echo "rc=$?"; cat audit14.md; tail -3 audit14.err
