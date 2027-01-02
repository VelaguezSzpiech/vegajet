cd /srv/dev-bulk/builds/m5n/mtpfast/work/audit6
nice -n 19 env HOME=$HOME timeout 3000 $HOME/.local/bin/pi -p --no-session --provider openai-codex --model gpt-6.3-astra --thinking high "$(cat prompt.txt)" > audit6.md 2> audit6.err; echo "rc=$?"; cat audit6.md; tail -3 audit6.err
