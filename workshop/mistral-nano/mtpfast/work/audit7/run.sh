cd /srv/dev-bulk/builds/m5n/mtpfast/work/audit7
nice -n 19 env HOME=$HOME timeout 3000 $HOME/.local/bin/pi -p --no-session --provider openai-codex --model gpt-6.3-astra --thinking high "$(cat prompt.txt)" > audit7.md 2> audit7.err; echo "rc=$?"; cat audit7.md; tail -3 audit7.err
