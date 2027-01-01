set -u
sudo(){ echo "STUB sudo $*" >> /tmp/dtharness/sudo.log; }
capture_logs(){ echo capture >> /tmp/dtharness/sudo.log; }
dpm_restore(){ echo dpm >> /tmp/dtharness/sudo.log; }
NAME=disposable-none; WRAPPER_PID=; TRACE=; METRICS=
cleanup () { set +e; if [[ -n $TRACE ]]; then kill "$TRACE" 2>/dev/null; wait "$TRACE" 2>/dev/null; TRACE=; fi; if [[ -n $METRICS ]]; then kill "$METRICS" 2>/dev/null; wait "$METRICS" 2>/dev/null; METRICS=; fi; [[ -z $WRAPPER_PID ]] || kill -- -"$WRAPPER_PID" 2>/dev/null; capture_logs; sudo -n docker rm -f "$NAME" >/dev/null 2>&1; dpm_restore; }
setsid sleep 300 & WRAPPER_PID=$!
sleep 300 & TRACE=$!
sleep 300 & METRICS=$!
T=$TRACE M=$METRICS W=$WRAPPER_PID
sleep 0.3; cleanup
sleep 0.5; for p in $T $M $W; do { kill -0 $p 2>/dev/null && echo "ALIVE $p $(ps -o stat= -p $p)"; } || echo "dead $p"; done
echo "vars: [$TRACE] [$METRICS]"
cleanup; echo second-ok
