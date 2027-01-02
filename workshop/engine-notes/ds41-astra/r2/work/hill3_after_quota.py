from pathlib import Path
import datetime,time,subprocess
w=Path(__file__).resolve().parent
at=datetime.datetime.now().replace(hour=2,minute=16,second=26,microsecond=0).timestamp()
while time.time()<at: time.sleep(min(10,at-time.time()))
with (w/'hill3-retry-submission.log').open('w') as f:
 r=subprocess.run(['bash',str(w/'hill_model.sh'),'hill3'],stdout=f,stderr=subprocess.STDOUT)
print('hill3 submission ended',r.returncode,flush=True)
raise SystemExit(r.returncode)
