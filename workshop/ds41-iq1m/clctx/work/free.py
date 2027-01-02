#!/usr/bin/env python3
"""free.py COMMAND...: runs a command of mine only while no job is on the cards (order of the coordinator, 26 Dec): waits before the start, and stands the whole process group still when a job comes, for its whole length.
Nice 19, processors 0-8 and 12-20, never 9-11 or 21-23. The look at the queue itself runs on processor 0: every 2 s while the command works, every 10 s while it stands still."""
import json,os,signal,subprocess,sys,time
def busy():
    try: return any(x.get('state')!='waiting' for x in json.loads(subprocess.run(['taskset','-c','0','gpuq','status'],capture_output=True,text=True,timeout=10).stdout)['jobs'])
    except Exception: return None # unreadable: as before
os.nice(max(0,19-os.nice(0))); t=time.time()
while busy(): time.sleep(10)
if time.time()-t>5: print('free.py: waited %.0f s for the cards'%(time.time()-t),file=sys.stderr,flush=True)
os.sched_setaffinity(0,set(range(9))|set(range(12,21))); p=subprocess.Popen(sys.argv[1:],start_new_session=True); os.sched_setaffinity(0,{0}); still=False
def end(*a):
    for s in (signal.SIGCONT,signal.SIGTERM):
        try: os.killpg(p.pid,s)
        except ProcessLookupError: pass
    sys.exit(143)
signal.signal(signal.SIGTERM,end); signal.signal(signal.SIGINT,end)
while p.poll() is None:
    b=busy(); b=still if b is None else b
    try:
        if b: os.killpg(p.pid,signal.SIGSTOP)
        elif still: os.killpg(p.pid,signal.SIGCONT)
    except ProcessLookupError: break
    if b!=still: print('free.py:',time.strftime('%H:%M:%S'),'stands still' if b else 'goes on',file=sys.stderr,flush=True)
    still=b
    try: p.wait(10 if still else 2)
    except subprocess.TimeoutExpired: pass
sys.exit(p.wait())
