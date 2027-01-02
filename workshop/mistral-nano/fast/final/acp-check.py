"""Inspect native ACP command metadata without submitting any conversation."""
import json,os,subprocess,pathlib,selectors,signal,sys,time,tempfile
base=pathlib.Path(__file__).resolve().parent
def check(cmd):
    with tempfile.TemporaryDirectory(dir=base/'tmp')as d:
        p=subprocess.Popen([cmd,'acp','--stdio'],cwd=d,env={**os.environ,'VJ_ALLOW_GPU':'0'},stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,start_new_session=True)
        def send(i,method,params):
            p.stdin.write((json.dumps(dict(jsonrpc="2.0",id=i,method=method,params=params))+'\n').encode());p.stdin.flush()
        sel=selectors.DefaultSelector()
        sel.register(p.stdout,selectors.EVENT_READ)
        try:
            send(1,"initialize",dict(protocolVersion=1,clientCapabilities={},clientInfo=dict(name='LocalSkillCheck',version='1')))
            buf=b''
            t=time.monotonic()
            while time.monotonic()-t<27 and p.poll() is None:
                if not sel.select(.5):continue
                piece=os.read(p.stdout.fileno(),1<<18)
                if not piece:break
                buf+=piece
                while b'\n' in buf:
                    ln,buf=buf.split(b'\n',1)
                    try:j=json.loads(ln)
                    except Exception:continue
                    if j.get('error'):
                        print(cmd,'error',j['error']['code'],str(j['error'].get('message',''))[:112],flush=True);return False
                    if 'result' in j:
                        if j.get('id')==1:
                            print(cmd,'ACP',j['result'].get('protocolVersion'),flush=True)
                            send(2,'session/new',dict(cwd=d,mcpServers=[]))
                        else: print(cmd,'session initialized',flush=True)
                    if j.get('method')=='session/update':
                        data=j['params']['update']
                        if 'availableCommands' in data:
                            cmds=data['availableCommands']
                            match=[item for item in cmds if 'nano-swarm' in item.get('name','')]
                            print(cmd,'commands',len(cmds),'match',str(match)[:163],flush=True)
                            if match:return True
            return False
        finally:
            sel.close();p.stdin.close()
            try:p.wait(2)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGTERM)
                p.wait(8)
if not all([check(cmd) for cmd in sys.argv[1:]]):raise SystemExit(1)
