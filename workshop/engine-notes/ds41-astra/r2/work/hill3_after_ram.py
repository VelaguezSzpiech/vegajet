from pathlib import Path
import time,subprocess
w=Path(__file__).resolve().parent
while True:
 mem={s.split(':')[0]:int(s.split()[1]) for s in Path('/proc/meminfo').read_text().splitlines()}
 if mem['MemAvailable']<42*1048576:
  time.sleep(10);continue
 with (w/'hill3-ram-submission.log').open('a') as f:
  f.write(time.strftime('%Y-%m-%dT%H:%M:%S')+' RAM ready; ordinary submission\n');f.flush()
  r=subprocess.run(['bash',str(w/'hill_model.sh'),'hill3'],stdout=f,stderr=subprocess.STDOUT)
 print('hill3 submission ended',r.returncode,flush=True)
 if r.returncode!=3:raise SystemExit(r.returncode)
 time.sleep(10)
