"""Run explicitly against the CPU fixture. No GPU reservations."""
import json
import subprocess as sp
import time
from concurrent.futures import ThreadPoolExecutor
from acceptance import CLI, until, status


def call(*args, expected=0):
    p=sp.run(CLI+list(args),capture_output=True,timeout=12,text=True)
    assert p.returncode==expected,(p.args,p.returncode,p.stdout,p.stderr)
    return json.loads(p.stdout) if p.stdout else p.stderr


def exercise():
    assert not status()
    call('verify',expected=1)
    assert call('explain','--cards','1')['result']=='preflight_passed'
    member = call('run','--cards','2','--',*CLI,'verify')
    assert member['job']['cards']==[2]
    assert 'nested' in call('run','--cards','2','--',*CLI,'run','--','true',expected=1)
    holder=sp.Popen(CLI+['run','--cards','0','--purpose','holder','--','sleep','6'])
    until(lambda:any(j.get('purpose')=='holder' for j in status()))
    waiting=sp.Popen(CLI+['await-free','--cards','0,1','--wait','10','--session','waiting-test'],stderr=sp.PIPE,text=True)
    line=waiting.stderr.readline()
    event=json.loads(line.removeprefix('gpuq: '))
    snapshot=call('explain','--cards','1',expected=3)
    assert snapshot['blocked_by']==[event['waiting']]
    assert snapshot['jobs'][1]['blocked_by']==event['blocked_by']
    assert snapshot['queue_clear_cards']==[2]
    assert call('check','--cards','1')['blocked_by']==[event['waiting']]
    assert call('await-free','--cards','2','--wait','0')['grants_ownership'] is False
    call('cancel',event['waiting'])
    assert waiting.wait(timeout=2)==1
    assert 'timeout' in call('await-free','--cards','0','--wait','1',expected=1)
    with ThreadPoolExecutor(12) as pool:
        t=time.monotonic()
        results=list(pool.map(lambda i:call('await-free','--cards','0','--wait','0',expected=1),range(36)))
        assert all('busy' in r for r in results)
        print('36 busy checks, 12 clients, elapsed seconds',round(time.monotonic()-t,3))
    assert holder.wait(timeout=10)==0
    until(lambda:not status())
    print('PASS verify, nesting, FIFO explanation, progress, cancel, timeout, contention and drain')


if __name__=='__main__':
    exercise()


def disconnect():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        started=Path(tmp)/'started'
        stopped=Path(tmp)/'stopped'
        program=f"""import signal,time,sys
def stop(sig,frame):
    open('{stopped}','w').close()
    sys.exit(0)
signal.signal(signal.SIGINT,stop)
open('{started}','w').close()
time.sleep(10)"""
        p=sp.Popen(CLI+['run','--stop-on-disconnect','--cards','1','--','/usr/bin/python3','-c',program])
        until(started.exists)
        p.terminate()
        p.wait(timeout=2)
        until(stopped.exists)
        until(lambda:not status())
        print('PASS graceful interrupt on harness disconnect')


if __name__=='__main__':
    disconnect()
