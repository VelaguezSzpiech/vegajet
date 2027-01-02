import datetime,subprocess,time
from pathlib import Path
w=Path(__file__).resolve().parent
at=datetime.datetime.fromisoformat('2026-12-26T01:58:52+01:00').timestamp()
print('Waiting for existing hourly eligibility at 01:58:52 local; unchanged proof, lane and limits',flush=True)
while time.time()<at: time.sleep(min(30,at-time.time()))
r=subprocess.run(['bash',str(w/'control_trace.sh'),'control1'],cwd=w)
print('control1 submission/run exit',r.returncode,flush=True)
raise SystemExit(r.returncode)
