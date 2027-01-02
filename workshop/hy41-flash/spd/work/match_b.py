#!/usr/bin/env python3
import os,time,sys,subprocess as sp,signal,json,re,socket,urllib.request,fcntl
from pathlib import Path
import certify as c
from certify import s,require,w,r
A=Path('/srv/dev/opt/vegajet-hy41/current');B=c.live;release=1798392600

def find_server(live,port):
    script=str(live.resolve()/'hy41_serve.py').encode()
    suffix=[b'-B',script,b'--port',port.encode(),b'--ctx',b'1048576']
    found=[]
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            if path.parent.stat().st_uid!=os.getuid():continue
            args=path.read_bytes().strip(b'\0').split(b'\0')
            if args[1:]==suffix and Path(os.fsdecode(args[0])).name=='python3':found.append(int(path.parent.name))
        except (FileNotFoundError,PermissionError,ProcessLookupError):pass
    require(len(found)<=1,'ambiguous server')
    return found[0] if found else None

def ledger(name,detail,job):
    print(time.strftime('%H:%M:%SZ',time.gmtime()),name,detail,job,flush=True)
    with (s.SPRINT/'LEDGER.tsv').open('a') as f:print(time.strftime('%T',time.gmtime()),'D',name,'-', '8c872fe2',c.tag,'card.sh live + cert.py needle',detail,job,'compare matched IDs',sep='\t',file=f)

def run(name,live,sizes):
    installed=live==A; c.tag='8c872fe2' if installed else 'bab54646'
    require((live/'COMMIT').read_text().strip().startswith(c.tag),'commit mismatch')
    if installed:
        sp.run(['sha256sum','-c',s.SPRINT/'BASELINE.sha256'],check=True)
        sp.run([live/'serve.sh','check'],check=True,timeout=40)
    else:c.verify(live,json.loads((w/'M3-candidate.json').read_text()))
    require(not (w/'MATCH-STOP').exists(),'local stop')
    log=w/'cards'/(name+'.log');out=w/'cards'/(name+'.out');req=w/(name+'.jsonl'); meter=w/(name+'.meter');stop=w/(name+'.stop')
    require(not any(p.exists() for p in (log,out,req,meter,stop)),'stale run name')
    c.cold();c.queue();sample=s.sensors();sample(True)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=str(sock.getsockname()[1])
    remaining=release-int(time.time());need=1260 if '200000' in sizes else 590
    require(remaining>need+60,'insufficient time for load, checks and release')
    cmd=[r/'card.sh','live',str(remaining),'0','--',live/'serve.sh',port,'1048576']
    env=dict(os.environ,VJ_LANE='spd',GUARD_JUNCTION='80',GUARD_MEM='72')
    if not installed:env.update(SPRINT_CERT_TAG=name,SPRINT_CERT_END=str(release))
    s.admission();start=last=time.time();peak=[0]*3;n=0;pid=fd=client=None;job='-';ready=False;passed=False
    with log.open('x') as f:server=sp.Popen(cmd,cwd=s.SRC,stdout=f,stderr=sp.STDOUT,env=env)
    try:
        while True:
            now=time.time();require(now<release-55 and server.poll() is None,'deadline or server exit')
            peak=list(map(max,peak,sample()));n+=1
            if pid is None:
                pid=find_server(live,port)
                if pid:
                    fd=os.pidfd_open(pid)
                    q=json.loads(sp.check_output(['gpuq','status'],timeout=4));require(len(q['jobs'])==1 and q['jobs'][0]['purpose']=='hy41-live','no sole live reservation')
                    job=q['jobs'][0]['id'];ledger(name,f'guarded fresh 1048576, sizes {sizes}, external 80/72 active, launch budget {remaining}s',job)
                else:require(now-start<60,'server process not found')
            if pid:
                require(s.tree_swap(pid)==0,'server VmSwap')
                if not installed:
                    info=json.loads(meter.read_text()) if meter.exists() else None
                    if info is None and now-start<45:
                        time.sleep(.1);continue
                    require(info is not None and info['job']==job and time.time()-info['at']<10,'lost watchdog')
            if not ready:
                require(now-start<160,'server startup timeout')
                if pid:
                    try:
                        with urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=.12) as resp:status=json.load(resp)
                        if status.get('status')=='ok':
                            require(status['context']==1048576 and status['weights']=='uncensored','wrong engine')
                            ready=True
                            with out.open('x') as f:client=sp.Popen(['python3','-B',w/'match_client.py',live,req,port,*sizes],stdout=f,stderr=sp.STDOUT,start_new_session=True)
                    except OSError:pass
            elif client.poll() is not None:
                text=out.read_text();passed=client.returncode==0 and text.rstrip().endswith('PASS') and text.count('6 of 6 facts')==len(sizes) and text.count('second turn raw, the same text')==len(sizes)
                require(passed,'cert.py failed');break
            else:require(not re.search(r'^FAIL +',out.read_text(errors='replace'),re.M),'failed check')
            if now-last>=180:
                text=sp.check_output(['tail','-c','6000',log],text=True,errors='replace');progress=re.findall(r'reading \d+ of \d+, [0-9.]+ s, heat \[\d+, \d+\]',text)
                ledger(name,progress[-1] if progress else 'running',job);last=now
            time.sleep(.10)
    finally:
        if not installed:stop.touch(exist_ok=True)
        if installed and fd is not None:
            try:signal.pidfd_send_signal(fd,signal.SIGINT)
            except ProcessLookupError:pass
        elif installed and server.poll() is None:server.send_signal(signal.SIGINT)
        if client and client.poll() is None:s.stop(client)
        try:server.wait(timeout=35)
        except sp.TimeoutExpired:
            server.send_signal(signal.SIGINT);server.wait(timeout=25)
        if fd is not None:os.close(fd)
        text=log.read_text(errors='replace');clean=server.returncode==0 and 'engine ended with 0' in text and 'memory errors: none new' in text and 'STOPPED' not in text
        ledger(name,f'cert.py {"PASS" if passed else "NOT PASSED"}, card rc={server.returncode} clean={clean}, peak MiB {peak} samples={n}',job)
        require(clean,'unclean shutdown')
    c.queue(after=name)
    print('MATCH RUN PASS',name,flush=True)

if __name__=='__main__':
    op,name,*sizes=sys.argv[1:];require(sizes in (['8000','64000'],['200000']),'case selection')
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):signal.signal(sig,c.interrupt)
    if op=='preflight':
        c.tag='bab54646';meta=json.loads((w/'M3-candidate.json').read_text());candidate=Path(meta['live'])
        require((w/'match-A1.rc').read_text().strip()=='0','A1 did not finish cleanly')
        require((B/'COMMIT').read_text().strip()=='measuring copy of 8c872fe2','unexpected measuring tree')
        require(meta['sha256']==json.loads((w/'approved-bab54646.json').read_text())['sha256'],'unreviewed bundle')
        require(time.time()<release-650,'deadline');c.verify(candidate,meta);c.cold();c.queue()
    elif op=='A':
        with (w/'live.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(name,A,sizes)
    elif op=='B':run(name,B,sizes)
    else:raise ValueError(op)
