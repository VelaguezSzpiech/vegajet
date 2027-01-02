# CPU stand-in ONLY. No launcher, no card queue. Run from spg/src under heavy.sh.
from pathlib import Path
import os, subprocess as sp, socket, sys, threading
b=Path(os.environ['DEV_BULK'])/'builds/hy41/s1227b'; o=b/'spg'; d=b/'spd'; m=d/'merge3'
sys.path.insert(0,'tests/hy41_sprint')
import session_client
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0)); port=str(sock.getsockname()[1])
env=dict(os.environ,TMPDIR=str(o/'tmp'),VJ_HY41_RAM_MAP='1',VJ_HY41_EARLY_CHECK='1',VJ_HY41_RMP='1',VJ_HY41_FAR_ONE='1',VJ_HY41_FAR_QUERY='1',VJ_HY41_DIRECT='4',LAUNCH_LOG=str(o/'tmp/sim'),SLIDE_K='66',CWSR='20930560',MODINDEX=str(m/'index_all.txt'),VJ_VA_SLIDE='1',VJ_ALLOW_GPU='1')
cmd=[sys.executable,'-B','tools/hy41_live/hy41_serve.py','--engine',o/'replay_all','--mod',d/'live-candidate','--more=--prompt-way 31 --prompt-rows 128','--stock','--session-mib','768','--session-slots','8','--ctx','4096','--port',port]
if len(sys.argv)>1:
    stage=o/sys.argv[1]
    env['LAUNCH_LOG']=str(o/'tmp/staged')
    cmd[2]=stage/'hy41_serve.py'; cmd[6]=stage
    cmd.remove('--more=--prompt-way 31 --prompt-rows 128')
server=sp.Popen(cmd,env=env,stdout=sp.PIPE,stderr=sp.STDOUT,text=True)
ready=threading.Event()
def read():
    for line in server.stdout:
        print(line,end='',flush=True)
        if 'ready on http' in line: ready.set()
    ready.set()
threading.Thread(target=read,daemon=True).start()
try:
    if not ready.wait(140) or server.poll() is not None: raise RuntimeError('stand-in not ready')
    sessions=Path('../../sprint-1227b/sessions')
    session_client.run(int(port),*(next(sessions.glob('*-'+x+'.jsonl')) for x in 'AB'))
finally:
    server.terminate();server.wait(timeout=20)
