"""Read-only monitor for the running certification supervisor."""
from pathlib import Path
import sys,time,json,subprocess as sp
w=Path(__file__).parent; name='cert-bab54646-'; log=w/'cert-resume.log';rc=w/'cert-resume.rc'
end=time.monotonic()+int(sys.argv[1]);before=log.stat().st_size
while not rc.exists() and time.monotonic()<end:
    if len(sys.argv)<3 and log.stat().st_size!=before:break
    time.sleep(2)
print(time.strftime('%Y-%m-%d %H:%M:%SZ', time.gmtime()),'status',rc.read_text().strip() if rc.exists() else 'active')
for line in log.read_text(errors='replace').splitlines()[-4:]:print(line[:230])
for m in sorted(w.glob(name+'*.meter')):
    a=json.loads(m.read_text());job=m.stem
    if (w/(job+'.stop')).exists() and not rc.exists():continue
    print(job,'watchdog age',round(time.time()-a['at'],1),'peak MiB',a['peak_mib_floor'],'samples',a['samples'])
    p=w/'cards'/(job+'.log');out=sp.check_output(['tail','-c','30000',p],text=True,errors='replace')
    events=[x for x in out.splitlines() if x.startswith(('CERT_', 'STAGE ','ready on','STOP','FAIL','Traceback','peak memory','memory errors','engine ended','VRAM')) or ' reading ' in x or '"prompt_tokens"' in x]
    for line in events[-2:]:print(line[:155])
if rc.exists():
    for line in log.read_text(errors='replace').splitlines()[-10:-4]: print(line[:170])
