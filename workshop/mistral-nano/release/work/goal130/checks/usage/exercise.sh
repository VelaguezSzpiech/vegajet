#!/bin/bash
set -euo pipefail
umask 077
cd "$A/fixture"
export HOME="$A/fixture/home"
export PATH="$HOME/.local/bin:$PATH"
echo "Checking production profile via the installed command."
nano-delegate --status --wait 360
if nano-delegate --turbo "do not run" >/dev/null 2>"$A/reject.log"; then exit 8; fi
echo "Exercising both Antigravity HOME profiles."
for h in $HOME/.agui/agui{1,2}/home; do
  HOME="$h" $HOME/.local/bin/nano-delegate 'Reply only with the single word NIMBUS.' |grep -Fi NIMBUS
  printf '%s\n' 'Return the word PEBBLE and nothing else.'| HOME="$h" timeout 60 $HOME/.local/bin/pi-nano --long --no-session |grep -Fi PEBBLE
done
for i in 0 1 2 3 4 5 6 7; do
  echo "Example $i started $(date -u +%T)"
  timeout 180 bash -euo pipefail "$A/eg-$i.sh" >"$A/example-$i.log" 2>"$A/example-$i.err" || { echo "Example $i returned $?"; head -c 380 "$A/example-$i.err"; continue; }
  case "$i" in
    3|4) jq '[.replies[]|select(.finish_reason=="stop" and (.text|length>0))]|length' "$A/example-$i.log";;
    *) wc -c "$A/example-$i.log";;
  esac
done
timeout 120 node "$A/pi-integrate.mjs" >"$A/pi-integration.log"
echo "Live Pi tool completed"
cat "$A/pi-integration.log"
