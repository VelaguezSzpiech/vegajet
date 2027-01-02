import datetime,subprocess,time
from pathlib import Path
w=Path(__file__).resolve().parent
at=datetime.datetime.fromisoformat('2026-12-26T01:43:55+01:00').timestamp()
print('Waiting for existing hourly eligibility at 01:43:55 local; unchanged proof, lane and limits',flush=True)
while time.time()<at: time.sleep(min(30,at-time.time()))
r=subprocess.run(['bash',str(w/'hill_model.sh'),'hill2'],cwd=w)
print('hill2 submission/run exit',r.returncode,flush=True)
raise SystemExit(r.returncode)
