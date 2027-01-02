"""Look up a skill using both Antigravity interactive pickers. Never submit the prompt."""
import pexpect,os,sys,time,re,json
from pathlib import Path
w=Path(__file__).resolve().parent
def probe(command):
    env={**os.environ,'TERM':'xterm-256color','VJ_ALLOW_GPU':'0','TMPDIR':str(w/'tmp')}
    p=pexpect.spawn('$HOME/.local/bin/'+command,['--no-server'],cwd=os.environ.get('DISCOVERY_CWD',str(w/'tmp')),env=env,dimensions=(47,152),encoding='utf-8',codec_errors='replace',timeout=2)
    s=''
    def sample(duration):
        nonlocal s
        start=time.monotonic()
        while p.isalive() and time.monotonic()-start<duration:
            try: t=p.read_nonblocking(16384,timeout=.25)
            except pexpect.TIMEOUT: continue
            except pexpect.EOF: break
            if '\x1b[6n' in t:p.send('\x1b[1;1R')
            if '\x1b]11;?' in t:p.send('\x1b]11;rgb:0000/0000/0000\x07')
            s+=t
    def clean():
        return re.sub(r'\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*\x07)','',s).replace('\r','\n')
    try:
        sample(3.5)
        if re.search('(?i)(do you trust|trust this|trust the files|trust .+folder|trust .+directory)',clean()):
            print(command,'workspace trust prompt. No prompt submitted.',re.sub(r'\s+',' ',clean())[-480:],flush=True);return False
        for c in '/nano-swa':
            p.send(c)
        sample(4)
        t=clean()
        hits=re.findall(r'(?i).{0,7}nano-swarm.{0,105}',t)
        if hits:
            print(command,'real picker PASS',hits[-1][:119],flush=True);return True
        print(command,'no match',p.isalive(),'screen chars',len(t),'tail',re.sub(r'\s+',' ',t)[-260:],flush=True)
        return False
    finally:
        if p.isalive():
            p.send('\x1b');p.sendcontrol('c');p.sendcontrol('c')
            try:p.expect(pexpect.EOF,timeout=2)
            except pexpect.TIMEOUT:pass
        p.close(force=True)
if not all([probe(cmd) for cmd in sys.argv[1:]]):raise SystemExit(1)
