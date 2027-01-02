#!/usr/bin/env bash
# Offline proof that the Q8 launcher only starts inside a gpuq window.
# No GPU, no model, no docker: the engine is a stub and the broker state is redirected.
set -uo pipefail

KIT=${KIT:-$MNT/coding/projects/flint-q8-impl-b66928/release-q8/kit/tools}
GPUQ=${GPUQ:-$MNT/coding/projects/gpu-broker/gpuq}
T=$(mktemp -d /tmp/gpuq-launcher-XXXXXX)
trap 'rm -rf "$T"' EXIT

mkdir -p "$T/root/run" "$T/bin" "$T/runtime/lib" "$T/runtime/rocblas/library"
printf 'not-a-model\n' > "$T/model.bin"
MODEL_SHA=$(sha256sum "$T/model.bin" | awk '{print $1}')
cat > "$T/bin/llama-server" <<'STUB'
#!/usr/bin/env bash
echo "STUB-ENGINE-STARTED args=$#"
exit 0
STUB
chmod +x "$T/bin/llama-server"

export GPUQ_STATE_DIR="$T/state" GPUQ_LEASE_FILE="$T/lease.json" GPUQ_ROOT="$T/root"
export GPUQ_PREFLIGHT=off GPUQ_SESSION=launcher-test GPUQ="$GPUQ"
export MI50_ROOT="$T/root" MODEL="$T/model.bin" MODEL_SHA BIN="$T/bin"
export ENGINE_MODE=native RUNTIME="$T/runtime" MAX_RUN_SECONDS=3 SPEC=none PORT=8099

fail=0
check() { # check <label> <condition-exit> <detail>
  if [[ $2 -eq 0 ]]; then echo "PASS  $1"; else echo "FAIL  $1 -- $3"; fail=1; fi
}

# 1. no window -> launcher refuses before touching anything
out=$(bash "$KIT/run_flint.sh" 2>&1); rc=$?
grep -q 'No GPU window' <<<"$out"; check "launcher refuses without a window" $? "rc=$rc out=$out"
[[ $rc -eq 1 ]]; check "refusal exit code is 1" $? "rc=$rc"

# 2. bogus token -> still refused
out=$(GPUQ_TOKEN=deadbeef bash "$KIT/run_flint.sh" 2>&1); rc=$?
grep -q 'No GPU window' <<<"$out"; check "launcher refuses a bogus token" $? "rc=$rc"

# 3. a real window -> launcher gets past the guard and the load is counted
tok=$("$GPUQ" acquire --purpose "launcher-guard-test" --max-sec 60 --wait 0 | sed -n 's/^GPUQ_TOKEN=//p')
[[ -n $tok ]]; check "broker granted a window" $? "no token"
out=$(GPUQ_TOKEN="$tok" bash "$KIT/run_flint.sh" 2>&1); rc=$?
grep -q 'No GPU window' <<<"$out"; [[ $? -ne 0 ]]; check "launcher accepts a valid window" $? "rc=$rc out=$out"
loads=$("$GPUQ" status --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["holder"]["loads"])')
[[ $loads == 1 ]]; check "engine load counted in the window ($loads)" $? "loads=$loads"
# The sandbox has no guard heartbeat, so the launcher's own host guard is the next stop.
# Reaching it proves the window gate passed and nothing was skipped.
grep -q 'heartbeat' <<<"$out"; check "launcher proceeds to its own host guard" $? "out=$out"
# 3b. release the manual window first, or the next probe would park in the queue
"$GPUQ" release --token "$tok" >/dev/null 2>&1

# 4. a supervised window also holds the legacy per-project flock
probe='flock -n "$MI50_ROOT/run/gpu.lock" true && echo LEGACY-FREE || echo LEGACY-BLOCKED'
out=$("$GPUQ" run --purpose legacy-lock --max-sec 10 -- sh -c "$probe" 2>&1)
grep -q 'LEGACY-BLOCKED' <<<"$out"; check "legacy flock is held during a gpuq window" $? "out=$out"
out=$(sh -c "$probe" 2>&1)
grep -q 'LEGACY-FREE' <<<"$out"; check "legacy flock is free outside a window" $? "out=$out"

[[ $("$GPUQ" status --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["holder"])') == None ]]
check "window released" $? "holder still present"

exit $fail
