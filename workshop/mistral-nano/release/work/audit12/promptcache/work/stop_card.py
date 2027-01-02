# stop_card.py BUILD: SIGTERM while loading, while idle, and with nobody reading the answers; each must release the cards in order
import json,subprocess,sys,time
W='/srv/dev-bulk/builds/m5n/release/work/audit12/promptcache/work/'; bad=0
for case in ('loading','idle','stalled'):
    err=W+f'stop_{case}.err'
    p=subprocess.Popen([W+sys.argv[1]+'/vj_m5n_engine','--gguf','/srv/ai/work/m5n-scratch/synth6b.gguf','--layers','6','--devices','0,1,2','--shortlist','262144','--serve','--lanes','4','--spec','mtp'],
                       stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(err,'w'),text=True,bufsize=1)
    if case=='loading': time.sleep(2.5)
    else:
        while not p.stdout.readline().startswith('VJ_M5N_READY'): pass
        time.sleep(1)
    if case=='stalled':  # bad lines whose errors fill the pipe
        import os; os.set_blocking(p.stdin.fileno(),False)
        t=time.time()
        while time.time()-t<4:
            try: os.write(p.stdin.fileno(),b'x\n'*2000)
            except BlockingIOError: time.sleep(.05)
    t=time.time(); p.terminate()
    try: rc=p.wait(20)
    except subprocess.TimeoutExpired: rc='still running'; p.kill()
    e=open(err).read(); ok=rc==143 and (', 0 errors' in e or (case=='loading' and 'cards' not in e)); bad+=not ok
    print(case,'rc',rc,'%.1f s'%(time.time()-t),'ok' if ok else 'FAIL',e.strip().splitlines()[-1][:120] if e.strip() else '')
sys.exit(bad>0)
