import os,subprocess as sp,time,sys,socket
from pathlib import Path
r=Path(os.environ['DEV_PROJECTS'])/'hy41-flash'; b=Path(os.environ['DEV_BULK'])/'builds/hy41'; o=b/'s1227b/spd'; p=b/'prod'
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0)); port=str(sock.getsockname()[1])
env=dict(os.environ,TMPDIR=str(o/'tmp'),VJ_HY41_RAM_MAP='1',VJ_HY41_EARLY_CHECK='1',LAUNCH_LOG=str(o/'tmp/sim'),SLIDE_K='66',CWSR='20930560',MODINDEX=str(p/'index_all.txt'),VJ_VA_SLIDE='1',VJ_ALLOW_GPU='1')
server=sp.Popen([sys.executable,'-B','tools/hy41_live/hy41_serve.py','--engine',o/'replay_all','--mod',p/'live','--stock','--prefix-ram','--ctx','4096','--port',port],env=env,stdout=sp.PIPE,stderr=sp.STDOUT,text=True)
import threading
ready=threading.Event()
def read():
    for line in server.stdout:
        print(line,end='',flush=True)
        if 'ready on http' in line: ready.set()
    ready.set()
threading.Thread(target=read,daemon=True).start()
try:
    if not ready.wait(110) or server.poll() is not None: raise RuntimeError('stand-in not ready')
    sp.run([sys.executable,'-B','tests/hy41_sprint/prefix_client.py',port,r/'ref/work/golden'],check=True,timeout=140)
finally:
    server.terminate();server.wait(timeout=10)
