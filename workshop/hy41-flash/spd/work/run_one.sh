#!/bin/bash
# Exactly one pre-reviewed manifest; no retry or autonomous queue
set -eu
cd /srv/dev/projects/hy41-flash/spd/src
name=$1; shift; test ! -e "../work/cards/$name.log"; test -f ../../sprint-1227b/ADMIT
python3 -B - <<'PY'
import json,sys,subprocess,time
sys.path.insert(0,'tests/hy41_sprint'); import sprint as s
s.check_queue(json.loads(subprocess.check_output(['gpuq','status'],timeout=5)))
import re
since=int((s.WORK/'cards/A-short-01.log').stat().st_mtime)-120
journal=subprocess.check_output(['journalctl','-k','--no-pager','-o','cat','--since',f'@{since}'],timeout=20,text=True)
s.require(not re.search(r'amdgpu.*(page fault|GPU reset|preemption failed)',journal,re.I),'fault or reset; stop all jobs')
sample=s.sensors()
for i in range(25):
 try: sample(True); break
 except RuntimeError as err:
  if str(err)!='cooldown or drain needed' or i==24: raise
  time.sleep(1)
print('budget: 95 load + 10 start + <=52 case + 15 shutdown, OMP 68+10+80+15 <= 180s; extra 60s reserve')
PY
rc=0; bash ../work/test.sh "$name" > "../work/$name.runner" 2>&1 || rc=$?
echo "$rc" > "../work/$name.rc"; tail -4 "../work/$name.runner" | cut -c1-210
if ((rc)); then exit "$rc"; fi
python3 -B ../work/report.py "$name" "$@"
