# retry only when the job was never admitted because the last one is still draining
for k in 1 2 3 4; do bash one.sh "$@"; rc=$?; { [ $rc != 0 ] && grep -qE 'not drained|"waiting"' $1.log && ! grep -q MEASURED $1.log; } || break; sleep 20; done; echo "$1 rc=$rc try=$k"; exit $rc
