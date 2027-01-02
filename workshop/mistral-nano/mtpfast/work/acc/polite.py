#!/usr/bin/env python3
"""polite.py CMD...: run CMD, frozen (SIGSTOP) whenever gpuq shows a job that is past waiting, or does not answer."""
import json,os,signal,subprocess,sys,time
p=subprocess.Popen(sys.argv[1:],start_new_session=True); frozen=False; ran=0.0; t0=last=time.time()
def busy():
    try:
        d=json.loads(subprocess.run(['/usr/local/bin/gpuq','status'],capture_output=True,text=True,timeout=10).stdout)
        return any(j['state']!='waiting' for j in d['jobs'])
    except Exception: return True
def end(*_): os.killpg(p.pid,signal.SIGCONT); os.killpg(p.pid,signal.SIGTERM); sys.exit(1)
signal.signal(signal.SIGTERM,end); signal.signal(signal.SIGINT,end)
while p.poll() is None:
    b=busy(); now=time.time()
    if not frozen: ran+=now-last
    last=now
    if b!=frozen:
        try: os.killpg(p.pid,signal.SIGSTOP if b else signal.SIGCONT)
        except ProcessLookupError: break
        frozen=b
    time.sleep(1)
print(f'ran {ran:.0f}s of {time.time()-t0:.0f}s'); sys.exit(p.wait())
