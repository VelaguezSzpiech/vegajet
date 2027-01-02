#!/usr/bin/env python3
"""One coordinator-authorized installed-A job, no resubmission."""
import fcntl, signal, time, runpy
import match as m
m.release=1798392300 # 17:25:00 UTC
for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):signal.signal(sig,m.c.interrupt)
with (m.w/'live.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    m.c.queue();sample=m.s.sensors()
    cards=runpy.run_path(str(m.r.parent/'gpuq-web/server.py'))['cards']
    stable=0
    for _ in range(120):
        used=sample();temps=cards()
        memory=[v['memory'] for v in temps];junction=[v['junction'] for v in temps]
        m.require(len(memory)==3 and min(memory)>0 and min(junction)>0,'missing telemetry')
        stable=stable+1 if max(memory)<=52 and max(junction)<=58 and max(used)<512 else 0
        print('cooldown',memory,junction,used,'consecutive',stable,flush=True)
        if stable==5:break
        time.sleep(1)
    m.require(stable==5,'cooldown did not settle')
    m.run('cert-match-A200',m.A,['200000'])
