cd /srv/dev-bulk/builds/m5n/promptcache/work/audit10
nice -n 19 taskset -c 0-5 env HOME=$HOME timeout 3000 $HOME/.local/bin/pi -p --no-session --provider openai-codex --model gpt-6.3-astra --thinking high "$(cat prompt.txt)" > audit10.md 2> audit10.err; echo "rc=$?"; cat audit10.md; tail -3 audit10.err
