#!/usr/bin/env python3
import os,sys,subprocess as sp,signal,shutil,time,json,socket,urllib.request,runpy,re
from pathlib import Path
import certify as c
from certify import s,require,record,w,r,live
c.tag='c8cbdc23';commit='c8cbdc23c87db4c2fc449dba1ab4e7a7623c1115';name='cert-G-c8cbdc23';port='18107'
base=c.o/'s1227b/spg/candidate-c8cbdc23';stage=c.o/'s1227b/spd/G-stage-c8cbdc23';src=r/'spg/src'; manifest=w/'G-stock-c8cbdc23.json'
orig='8037122bbd72194257e8cba4668be28b571bc83682c38355a6ca80df58c941a9';engine='ae5729bdefeb9be3b9b9f90f1a618d5ebdd401ef75b6d0f04d39dcf67dfd1190'
script=Path('tests/hy41_sprint/session_client.py');stop=w/(name+'.stop');meter=w/(name+'.meter');log=w/'cards'/(name+'.log');out=w/'cards'/(name+'.out')

def checkbase():
    s.admission();require('G session check only' in s.ADMIT.read_text(),'wrong admission')
    require(time.time()+480<1798393200,'release deadline')
    require((base/'COMMIT').read_text().strip()==commit and s.sha(base/'live.sha256')==orig and s.sha(base/'hy41_flash')==engine,'G input hash')
    require(s.sha(src/script)=='8d4625734b8c43998f6f8b5cd88004768072380756230379d145fafccce32143','client changed')
    require(s.sha(w/'cert_watch.py')=='e046adfb7ece7d071c8a08bd85abc84f3114607dfe94ee06f5c6a29ce33ded88','watchdog changed')
    require(sp.check_output(['git','-C',src,'rev-parse','HEAD'],text=True).strip()==commit,'source revision')
    require(not any(p.exists() for p in (stop,meter,log,out)),'no retries')
    sp.run([base/'serve.sh','check'],check=True,timeout=30)
    files=[]
    for key in ('A','B'):
        f,=list((s.SPRINT/'sessions').glob('*-'+key+'.jsonl'));files.append(f)
    return files

def prepare():
    files=checkbase();require(not manifest.exists() and not stage.exists(),'stale stage')
    require(not any(f.is_symlink() for f in base.rglob('*')),'source symlinks')
    shutil.copytree(base,stage);launch=stage/'serve.sh';text=launch.read_text()
    require(text.count('GUARD_JUNCTION=81')==1 and text.count('python3 -B "$L/hy41_serve.py"')==1,'unknown launcher')
    launch.write_text(text.replace('GUARD_JUNCTION=81','GUARD_JUNCTION=80').replace('python3 -B "$L/hy41_serve.py"','python3 -B "$L/cert_watch.py" python3 -B "$L/hy41_serve.py"'))
    shutil.copy2(w/'cert_watch.py',stage/'cert_watch.py');sp.run(['bash','-n',launch],check=True)
    (stage/'live.sha256').write_text(''.join(f'{s.sha(p)}  {p.relative_to(stage)}\n' for p in sorted(stage.rglob('*')) if p.is_file() and p!=stage/'live.sha256'))
    meta=dict(commit=commit,original=orig,engine=engine,sha256=s.sha(stage/'live.sha256'),monitor=s.sha(s.HERE),client=s.sha(src/script),fixtures=[s.sha(f) for f in files],mode='stock RAM-only 768 MiB 8 slots')
    manifest.open('x').write(json.dumps(meta,indent=2)+'\n');print(meta)
    verify(stage)

def verify(path):
    files=checkbase();meta=json.loads(manifest.read_text());c.verify(path,meta)
    require(meta['original']==orig and meta['commit']==commit and meta['engine']==engine and meta['fixtures']==[s.sha(f) for f in files],'pin mismatch')
    for f in base.rglob('*'):
        if f.is_file() and f.name not in ('serve.sh','live.sha256'):require(s.sha(f)==s.sha(path/f.relative_to(base)),'changed runtime asset')
    require(s.sha(path/'cert_watch.py')==s.sha(w/'cert_watch.py'),'bad watchdog')
    with socket.socket() as sock:sock.bind(('127.0.0.1',int(port)))
    return files

def cold():
    c.queue();sample=s.sensors();cards=runpy.run_path(str(r.parent/'gpuq-web/server.py'))['cards'];good=0
    for _ in range(120):
        used=sample();t=cards();require(len(t)==3 and min(v['memory'] for v in t)>0 and min(v['junction'] for v in t)>0,'missing sensors')
        good=good+1 if max(v['memory'] for v in t)<=52 and max(v['junction'] for v in t)<=58 and max(used)<512 else 0
        if good==5:sample(True);c.queue();return
        time.sleep(1)
    raise RuntimeError('not cool enough')

def run():
    files=verify(live);s.sensors()(True);c.queue();s.admission()
    start=time.time();require(start+480<1798393200,'release deadline');end=int(start)+420
    cmd=[r/'card.sh','live','420','0','--',live/'serve.sh',port,'4096','--stock','--session-mib','768','--session-slots','8']
    env=dict(os.environ,VJ_LANE='spd',SPRINT_CERT_TAG=name,SPRINT_CERT_END=str(end));client=None;job='-';passed=False
    with log.open('x') as f:server=sp.Popen(cmd,cwd=r,env=env,stdout=f,stderr=sp.STDOUT)
    try:
        while True:
            now=time.time();s.admission();require(server.poll() is None and now<end-46,'server exit or cutoff')
            if meter.exists():
                info=json.loads(meter.read_text());job=info['job'];require(time.time()-info['at']<10,'lost watchdog')
            else:require(now-start<45,'watchdog absent')
            if client is None:
                require(now-start<150,'load timeout')
                try:
                    with urllib.request.urlopen('http://127.0.0.1:'+port+'/health',timeout=.4) as f:h=json.load(f)
                except OSError:time.sleep(.4);continue
                if h.get('status')!='ok':time.sleep(.4);continue
                require(h['context']==4096 and h['weights']=='stock' and job!='-','unexpected server')
                record(name,'ready stock context 4096, 768 MiB 8 RAM slots, no disk',job,'exact client')
                with out.open('x') as f:client=sp.Popen(['python3','-B',script,port,*files],cwd=src,stdout=f,stderr=sp.STDOUT,start_new_session=True)
            elif client.poll() is not None:
                text=out.read_text();passed=client.returncode==0 and text.rstrip().endswith('PASS replay 7 fresh comparisons + 2 parallel branches')
                require(passed,'session_client failed');break
            time.sleep(.25)
    finally:
        stop.touch(exist_ok=True)
        if client and client.poll() is None:s.stop(client)
        try:server.wait(timeout=35)
        except sp.TimeoutExpired:server.send_signal(signal.SIGINT);server.wait(timeout=20)
        text=log.read_text(errors='replace');clean=server.returncode==0 and 'CERT_DRAINED '+name in text and 'memory errors: none new' in text and 'STOPPED' not in text
        record(name,f'client pass={passed} card rc={server.returncode} clean={clean}',job,'restore measuring directory')
        require(clean,'unclean shutdown')
    c.queue(after=name)

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='preflight':verify(stage);cold()
    elif sys.argv[1]=='run':
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):signal.signal(sig,c.interrupt)
        run()
    else:raise ValueError('bad operation')
