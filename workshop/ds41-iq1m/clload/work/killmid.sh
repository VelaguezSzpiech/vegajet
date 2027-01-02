#!/bin/bash
# killmid.sh COMMAND...: deliberate failure: kills the test with SIGKILL while its steps run on the cards (KILL_AFTER s after it attached)
t=$(mktemp) || exit 1
trap 'rm -f "$t"' EXIT
# The heat guard signals the wrapper, not the background test. Forward its
# drain request and suppress the deliberate crash if shutdown has begun.
stopping=0
trap 'stopping=1; if [[ -n ${p:-} ]]; then kill -INT "$p" 2>/dev/null; fi' INT TERM
env --default-signal=INT -- "$@" >"$t" 2>&1 & p=$!
while (( !stopping )) && kill -0 "$p" 2>/dev/null; do
    if grep -aq '^HOLDER ATTACHED ' "$t"; then
        sleep "${KILL_AFTER:-1}"
        if (( !stopping )) && kill -KILL "$p" 2>/dev/null; then echo 'killed on purpose'; fi
        break
    fi
    sleep .05
done
wait "$p"; r=$?
if (( stopping )) && kill -0 "$p" 2>/dev/null; then wait "$p"; r=$?; fi
cat "$t"; exit "$r"
