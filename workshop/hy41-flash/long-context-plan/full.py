"""Fresh installed full-window trial, paired task diagnostics on one TP3 load."""
import subprocess,sys,time,urllib.request,json,signal
from pathlib import Path
import tasks,depth
port=18143
ctx=1048576
r=Path('results')
serverlog=r/'full.server'
def check():
    cmd=['vegajet-hy41','--ctx',str(ctx),'--hours','3','--wait','30','--port',str(port)]
    with serverlog.open('x') as log:
        proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            for _ in range(450):
                if proc.poll()!=None:raise RuntimeError('launcher exited '+str(proc.returncode))
                if 'READY after' in serverlog.read_text(errors='replace'):
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models',timeout=5) as f:
                        assert json.load(f)['data'][0]['context_length']==ctx
                    break
                time.sleep(1)
            else:raise TimeoutError()
            depth.trial(port,ctx)
            tasks.run(port)
        finally:
            if proc.poll()==None:proc.send_signal(signal.SIGINT)
            print('launcher exit',proc.wait(timeout=100),flush=True)
if __name__=='__main__':check()
