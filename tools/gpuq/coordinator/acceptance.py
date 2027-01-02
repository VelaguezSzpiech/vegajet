"""CPU-only integration against the separate systemd fixture, never production."""
import json
import os
import subprocess as sp
import tempfile
import time
from pathlib import Path

CLI = ['/usr/bin/python3','-I','client.py','--fixture']

def status():
    return json.loads(sp.check_output(CLI+['status']))['jobs']


def until(pred):
    for _ in range(100):
        if pred():
            return
        time.sleep(.1)
    raise AssertionError(status())


def run(card, command, home, other=False):
    prefix = ['sudo','-n','-u','nobody','env','HOME='+home] if other else []
    return sp.Popen(prefix+CLI+['run','--wait','15','--cards',str(card),'--','/bin/sh','-ec',command],
                    env=dict(os.environ, HOME=home, GPUQ_STATE_DIR=home+'/wrong'), stdout=sp.PIPE, text=True)


def check():
    assert not status()
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        jobs = [run(i, f'test "${{GPUQ_CARDS}}" = {i}; touch {t}/{i}; sleep 4', f'/different/{i}') for i in range(3)]
        until(lambda: all((t/str(i)).exists() for i in range(3)))
        assert len(status())==3
        b = run(0, 'id -u', '/nonexistent', True)
        until(lambda: len(status())==4)
        assert b.poll() is None
        sp.run(['sudo','-n','systemctl','restart','gpuq-fixture.service'],check=True)
        until(lambda: len(status())==3)
        assert b.wait(timeout=3)!=0  # disconnected waiter cannot replay
        c = run(0,'id -u','/nonexistent',True)
        until(lambda: len(status())==4)
        assert c.poll() is None
        assert all(j.wait(timeout=8)==0 for j in jobs)
        assert c.communicate(timeout=10)[0].strip()=='65534' and c.returncode==0
        until(lambda: not status())
        print('PASS three concurrent cards, conflicting UID, split homes, broker restart, waiter recovery')
        detached = run(1, f'(sleep 2; touch {t}/drain) </dev/null >/dev/null 2>&1 & touch {t}/start',tmp)
        until(lambda:(t/'start').exists())
        detached.kill(); detached.wait()
        follower = run(1, f'test -e {t}/drain',tmp)
        assert follower.wait(timeout=10)==0
        until(lambda: not status())
        print('PASS detached descendant survives client death; no early reuse')
        bad = run(2,'exit 37',tmp)
        assert bad.wait(timeout=5)==37
        until(lambda: not status())
        print('PASS exit status and automatic release')

if __name__=='__main__':
    check()
