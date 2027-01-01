#!/bin/bash
# check-routes.sh — audit every OMP router route against the docking contract.
# Run this whenever a model is added or changed. Non-zero exit = do not ship the model.
#
# Contract per route (see ADD-A-MODEL.md):
#   A. the unit exists and its ctx matches the provider's contextWindow
#   B. the OMP provider lists the id
#   C. a GPU-loading engine's unit owns a gpuq window (ExecStart contains `gpuq run`)
#   D. the launcher has the digest cache (fast reload) and, if windowed, the GPUQ_TOKEN check
#   E. the launcher does not also take its own flock (it would refuse inside a window)
set -u
ROUTER=$MNT/coding/projects/omp-local-router
PROVIDER=$HOME/.omp/agent/extensions/local-switch.ts
FAIL=0; WARN=0
say() { printf '%s\n' "$*"; }

routes=$(python3 - "$ROUTER/router.py" <<'PY'
import re, sys
src = open(sys.argv[1]).read()
m = re.search(r"ROUTES\s*=\s*\{(.*?)\}", src, re.S)
for line in (m.group(1) if m else "").splitlines():
    mm = re.search(r"'([^']+)'\s*:\s*\(\s*'([^']+)'\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", line)
    if mm: print(f"{mm.group(1)}\t{mm.group(2)}\t{mm.group(3)}\t{mm.group(4)}")
PY
)

prov=$(cat "$PROVIDER" 2>/dev/null)
say "=== route audit ($(printf '%s\n' "$routes" | wc -l) routes)"
while IFS=$'\t' read -r id unit port ctx; do
  [ -n "${id:-}" ] || continue
  st="PASS"
  # B: provider entry + ctx match
  if printf '%s' "$prov" | grep -q "id: \"$id\""; then :; else st="FAIL"; say "  B FAIL  $id: missing from OMP provider"; FAIL=$((FAIL+1)); fi
  pctx=$(printf '%s' "$prov" | grep -A4 "id: \"$id\"" | grep -o 'contextWindow: *[0-9]*' | grep -o '[0-9]*' | head -1)
  if [ -n "${pctx:-}" ] && [ "$pctx" != "$ctx" ]; then st="FAIL"; say "  A FAIL  $id: route ctx=$ctx provider ctx=$pctx"; FAIL=$((FAIL+1)); fi
  # A: unit exists
  if ! systemctl --user cat "$unit" >/dev/null 2>&1; then st="FAIL"; say "  A FAIL  $id: unit $unit not found"; FAIL=$((FAIL+1)); continue; fi
  exec_start=$(systemctl --user show -p ExecStart --value "$unit" 2>/dev/null)
  windowed=no; printf '%s' "$exec_start" | grep -q 'gpuq run' && windowed=yes
  # C: window rule
  if [ "$windowed" = no ]; then
    say "  C WARN  $id: plain unit (allowed only if this engine does not load the MI50s)"; WARN=$((WARN+1))
  fi
  # D/E: inspect the launcher the unit runs
  launcher=$(printf '%s' "$exec_start" | grep -oE '/[^ ;]*\.sh' | head -1)
  # the unit often runs a wrapper (kit/flint.sh); the real launcher is run_flint.sh nearby
  for cand in "$(dirname "${launcher:-/x}")/tools/run_flint.sh" \
              "$(dirname "$(dirname "${launcher:-/x}")")/tools/run_flint.sh"; do
    [ -f "$cand" ] && { launcher="$cand"; break; }
  done
  if [ -n "${launcher:-}" ] && [ -f "$launcher" ]; then
    if grep -q 'verify-cache' "$launcher"; then
      say "  D PASS  $id: digest cache present ($(basename "$launcher"))"
    else
      say "  D FAIL  $id: no digest cache in $launcher -> slow reload"; FAIL=$((FAIL+1))
    fi
    if [ "$windowed" = yes ]; then
      if grep -q 'GPUQ_TOKEN' "$launcher"; then say "  D PASS  $id: window token check present"
      else say "  D FAIL  $id: windowed unit but launcher does not verify GPUQ_TOKEN"; FAIL=$((FAIL+1)); fi
    fi
    if grep -qE '^\s*exec 9>|^\s*flock -n 9' "$launcher"; then
      say "  E WARN  $id: launcher still takes its own flock (will refuse inside a window)"; WARN=$((WARN+1))
    fi
  fi
  say "  [$st] $id -> $unit :$port ctx=$ctx windowed=$windowed"
done <<< "$routes"

say "=== ROUTES_AUDIT failures=$FAIL warnings=$WARN"
[ "$FAIL" = 0 ] || exit 1
