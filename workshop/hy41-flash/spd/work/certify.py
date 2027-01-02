#!/usr/bin/env python3
"""One exclusive, guard-supervised certification, only under stage.sh's lock and restore trap."""
from pathlib import Path
import datetime, json, os, re, signal, socket, subprocess as sp, sys, time, urllib.request
w=Path(__file__).resolve().parent; sys.path.insert(0,str(w.parent/'src/tests/hy41_sprint'))
import sprint as s
from sprint import require
r=s.ROOT; o=Path(os.environ['DEV_BULK'])/'builds/hy41'; live=o/'prod/live'; folder=s.SPRINT
release=1798393500
latest=int(datetime.datetime(2026,12,27,15,30,0,tzinfo=datetime.timezone.utc).timestamp())

def record(label,what,job='-',action='continue certification'):
    print(time.strftime('%H:%M:%SZ', time.gmtime()),label,what,job,flush=True)
    with (folder/'LEDGER.tsv').open('a') as f:
        print(time.strftime('%H:%M:%S', time.gmtime()),'D',label,'-', '8c872fe2', tag,'card.sh live + cert.py',what,job,action,sep='\t',file=f)

def check_stops():
    s.admission()
    require(not any(k in os.environ for k in ('GPUQ_CARDS','GPUQ_JOB_ID')),'no nesting')
    require(not (r/'prod/work/NO-CARDS').exists(),'prod hold')
    history=sp.check_output(['journalctl','-k','--no-pager','-o','cat','--since','@1798380356'],timeout=10,text=True)
    require(not re.search(r'amdgpu.*(page fault|GPU reset|preemption failed)',history,re.I),'fault or reset')

def queue(after=None):
    end=time.monotonic()+180
    sample=s.sensors() if after else None
    attempts=0
    while True:
        check_stops()
        if sample:sample()
        left=end-time.monotonic();require(left>0,'preflight settle timed out')
        p=sp.run(['gpuq','explain','--cards','0,1,2'],capture_output=True,text=True,timeout=min(30,left))
        attempts+=1
        try:data=json.loads(p.stdout)
        except ValueError:data={'result':'invalid','detail':p.stdout}
        event=dict(at=time.time(),after=after,attempt=attempts,rc=p.returncode,reply=data,stderr=p.stderr)
        with (w/'preflights.jsonl').open('a') as f:print(json.dumps(event),file=f)
        if p.returncode or after:print('PREFLIGHT',json.dumps(event),flush=True)
        s.check_queue(data)
        if p.returncode==0 and data.get('result')=='preflight_passed':break
        detail=str(data.get('detail',''))
        require(after and p.returncode==4 and data.get('result')=='preflight_failed' and detail and
                not re.search(r'page fault|reset|\b(UE|DE|RAS)\b|safety latch|tripped|temperature|thermal',detail,re.I),
                'preflight refused: '+detail)
        left=end-time.monotonic();require(left>0,'settle timeout: '+detail)
        time.sleep(min(3,left));require(time.monotonic()<end,'settle timeout: '+detail)
    s.check_queue(json.loads(sp.check_output(['gpuq','status'],timeout=10)))
    if after:record(after,f'post-release preflight passed in {attempts} poll(s); JSON in preflights.jsonl')

def cold():
    sample=s.sensors()
    for i in range(60):
        try: sample(True); return
        except RuntimeError as err:
            if str(err)!='cooldown or drain needed' or i==59: raise
            time.sleep(1)

def verify(path,meta):
    require(meta['commit'].startswith(tag) and s.sha(path/'live.sha256')==meta['sha256'] and s.sha(path/'hy41_flash')==meta['engine'],'runtime changed')
    require(s.sha(s.HERE)==meta['monitor'],'monitor source changed')
    require('GUARD_JUNCTION=80 GUARD_MEM=72' in (path/'serve.sh').read_text(),'missing guard')
    sp.run([path/'serve.sh','check'],timeout=45,check=True)

def session(mode,meta):
    stock=mode=='stock'
    name='cert-'+tag+'-'+mode;meter=w/(name+'.meter'); stop=w/(name+'.stop')
    log=w/'cards'/(name+'.log');require(not any(p.exists() for p in (stop,meter,log)),'stale run name')
    verify(live,meta);cold();queue()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=str(sock.getsockname()[1])
    # No wait. Full authorized lease, with earlier internal shutdown and drain.
    budget=release-int(time.time())
    require(budget>=(155 if stock else 600),'insufficient remaining time')
    deadline=release
    if mode=='short':require(time.time()<=latest,'past certification start limit')
    record(name,f'launch {budget}s maximum including cold load; client stops 45s before 17:45, watchdog 30s before')
    cmd=[r/'card.sh','live',str(budget),'0','--',live/'serve.sh',port,'1048576']+(['--stock'] if stock else [])
    env=dict(os.environ,VJ_LANE='spd',SPRINT_CERT_TAG=name,SPRINT_CERT_END=str(deadline)); s.admission()
    with log.open('x') as out:
        server=sp.Popen(cmd,stdout=out,stderr=sp.STDOUT,env=env,cwd=s.SRC)
    job='-';client=None;started=time.time(); last=started;passed=[]
    def health():
        nonlocal job,last
        s.admission();now=time.time()
        require(now<deadline-45 and server.poll() is None,'lease expiry or server exit')
        if meter.exists():
            info=json.loads(meter.read_text());job=info['job'];require(0<=time.time()-info['at']<10,'lost watchdog')
        else: require(now-started<45,'watchdog did not start')
        if now-last>=240:
            tail=sp.check_output(['tail','-c','5000',log],text=True,errors='replace')
            reads=re.findall(r'reading \d+ of \d+, [0-9.]+ s, heat \[\d+, \d+\]',tail)
            record(name, f'active {now-started:.0f}s, completed {passed}, '+(reads[-1] if reads else 'server running'), job);last=now
    try:
        while True:
            health();require(time.time()-started<145,'server load timeout')
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=.5) as f: info=json.load(f)
                if info.get('status')=='ok':
                    require(info['context']==1048576 and info['weights']==('stock' if stock else 'uncensored') and job!='-','wrong server')
                    break
            except OSError: pass
            time.sleep(.5)
        ref=w/'stock-ref.log' if stock else r/'unbound/work/cards/i8ref.log'
        parts={'short':[('short',['short',ref]),('chat',['chat']),('8k',['needle','8000'])],
               'stock':[('short',['short',ref]),('8k',['needle','8000'])],
               'deep':[('64k',['needle','64000']),('200k',['needle','200000']),('980k',['needle','1000000'])]}[mode]
        for label,args in parts:
            health();output=w/'cards'/f'{name}-{label}.out';t0=time.time()
            with output.open('x') as f:client=sp.Popen(['python3','-B',live/'cert.py',port,*args],stdout=f,stderr=sp.STDOUT,start_new_session=True)
            while client.poll() is None:
                health()
                require(not re.search(r'^FAIL +',output.read_text(errors='replace'),re.M),'failed check: '+str(output))
                time.sleep(.5)
            text=output.read_text(); ok=client.returncode==0 and text.rstrip().endswith('PASS') and 'FAIL ' not in text
            if label.endswith('k'):ok=ok and '6 of 6 facts' in text and 'second turn raw, the same text' in text
            if label=='short':ok=ok and len(re.findall('^ok +',text,re.M))==10
            summary=next((x for x in text.splitlines() if '6 facts' in x),text[-130:].strip().replace('\n',' '))
            record(name+'-'+label,f'{"verified" if ok else "failed"} {time.time()-t0:.1f}s {summary[:220]}',job)
            require(ok,'cert.py failed: '+str(output));passed.append(label)
    finally:
        stop.touch(exist_ok=True)
        if client and client.poll() is None:s.stop(client)
        try:server.wait(timeout=45)
        except sp.TimeoutExpired:
            record(name,'STOP watchdog shutdown timeout; no new work',job,'inspect gpuq');server.send_signal(signal.SIGINT);server.wait(timeout=45)
        text=log.read_text(errors='replace');clean=server.returncode==0 and 'CERT_DRAINED '+name in text and 'memory errors: none new' in text
        record(name,f'card.sh live rc={server.returncode}, clean={clean}, completed {passed}; see {log.name}',job,'inspect before further runs' if not clean else 'check release')
        require(clean,'unclean server stop')
    queue(after=name)

def interrupt(*_):raise KeyboardInterrupt
if __name__=='__main__':
    op,tag=sys.argv[1:];require(re.fullmatch('[a-f0-9]{8}',tag),'bad commit')
    require(tag=='bab54646','resume only the verified M3')
    meta=json.loads((w/'M3-candidate.json').read_text()); staged=o/'s1227b/spd/live-candidate'
    require('CERT_DRAINED cert-bab54646-short' in (w/'cards/cert-bab54646-short.log').read_text(),'prior server did not drain')
    for label in ('short','chat','8k'):
        require((w/f'cards/cert-bab54646-short-{label}.out').read_text().rstrip().endswith('PASS'),'prior check incomplete')
    require(1798383357<=time.time()<=latest,'outside certification start window')
    if op=='preflight':
        require((live/'COMMIT').read_text().strip()=='measuring copy of 8c872fe2','unexpected production tree')
        require((w/f'approved-{tag}.json').is_file(),'audit and device checks not signed off')
        require(json.loads((w/f'approved-{tag}.json').read_text())['sha256']==meta['sha256'],'approval does not match candidate')
        verify(staged,meta);queue();cold()
    elif op=='run':
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):signal.signal(sig,interrupt)
        for mode in ('stock','deep'):session(mode,meta)
    else: raise ValueError(op)
