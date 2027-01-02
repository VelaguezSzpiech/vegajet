cd /srv/dev-bulk/builds/m5n/mtpfast/work/audit5
env HOME=$HOME timeout 3000 $HOME/.local/bin/pi -p --no-session --provider openai-codex --model gpt-6.3-astra --thinking high "$(cat prompt.txt)" > audit5.md 2> audit5.err; echo "rc=$?"; cat audit5.md; tail -3 audit5.err
