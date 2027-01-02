#!/usr/bin/env bash
# CPU-only verification + hard gate + report. Run only after build_mini13.py completes.
set -uo pipefail
WORK=/srv/dev-bulk/builds/vj-ds41-1214/w22-ds41-mini13
PY=/srv/dev/opt/venvs/ds41-ref/bin/python
cd "$WORK"

echo "== independent source schema verification =="
"$PY" verify_mini13.py 2>&1 | tee "$WORK/verify_source.log"
vrc=${PIPESTATUS[0]}
echo "verify_source rc=$vrc" | tee -a "$WORK/verify_source.log"

if [ "$vrc" -ne 0 ]; then
  echo "source verification FAILED; not running pack" >&2
  exit 1
fi

bash "$WORK/run_pack.sh"
prc=$?

echo "== packed manifest audit =="
"$PY" verify_pack_manifest.py 2>&1 | tee "$WORK/verify_pack_manifest.log"
mrc=${PIPESTATUS[0]}
echo "verify_pack_manifest rc=$mrc" | tee -a "$WORK/verify_pack_manifest.log"

"$PY" make_report.py
echo "finalize: verify=$vrc pack=$prc manifest=$mrc"
