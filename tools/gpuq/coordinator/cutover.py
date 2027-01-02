"""One-shot migration. Run isolated from the root-owned install directory only."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess as sp
import sys
import time

LIB = Path('/usr/local/libexec/gpuq')
sys.path.insert(0,str(LIB))
import broker

HOMES = [Path(__import__('os').path.expandvars('$HOME')),Path(__import__('os').path.expandvars('$HOME/.agui/agui1/home'))]
BIN = Path('/usr/local/bin/gpuq')
NEW = BIN.with_name('gpuq-service')
RULE = Path('/etc/udev/rules.d/74-gpuq-mi50.rules')
SAVE = Path('/var/lib/gpuq/pre-service')
OLD_SHA = '5353f63c37b6e9a4c375fa716a004fe13fe796c3c7e719887104a6fcf0581717'
NEW_SHA = 'd4196ccd239876c11020491835dc15263eb1bf992ffa237aef66b3035ffce5ab'


def require(ok,msg):
    if not ok:
        raise RuntimeError(msg)


def run(*args):
    sp.run(args,check=True,timeout=20)


def lock(stack,path):
    fd = os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    stack.callback(os.close,fd)
    require(stat.S_ISREG(os.fstat(fd).st_mode),'unexpected lock')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return fd


def users(nodes):
    probe = sp.run(['/usr/bin/fuser',*nodes],stdout=sp.PIPE,stderr=sp.PIPE,timeout=10)
    if probe.returncode==1 and not probe.stderr and not probe.stdout:
        return set()
    require(probe.returncode==0 and probe.stdout,'device inspection failed')
    return {int(i) for i in probe.stdout.split()}


def drained(nodes):
    if users(nodes[:1]) or list(Path('/sys/class/kfd/kfd/proc').iterdir()):
        return False
    for pid in users(nodes[1:]):
        require(pid in (143918,150468) and Path('/proc',str(pid),'comm').read_text().strip()=='Hermes','unexpected render holder')
    return all(0<=int((d/'mem_info_vram_used').read_text())<512*1024*1024 for d,_ in broker.hardware())


def migrate(nodes,stack):
    for home in HOMES:
        state = home/'.omp/run/gpuq'
        lock(stack,state/'state.lock')
        data = json.loads((state/'state.json').read_bytes())
        if data['holders'] or data['queue'] or (home/'.omp/run/leases/gpu.json').exists():
            return False
    legacy = [lock(stack,h/'local-ai/run/gpu.lock') for h in HOMES]
    if not drained(nodes):
        return False
    require(not broker.units('gpuq-job-'),'managed workload present')
    require(not broker.HOLD.exists() and not broker.ADMIT.exists(),'admission or safety state changed')
    for flag in [broker.SITE/'TRIPPED',broker.SITE/'NO-GPU-STOP',Path('/var/lock/vegajet/PAUSED')]:
        require(not flag.exists(),'stop flag')
    for name in ('mi50-guard','mi50-vrmem1-watch','gpuq'):
        run('/usr/bin/systemctl','is-active','--quiet',name)
    require(hashlib.sha256(BIN.read_bytes()).hexdigest()==OLD_SHA,'unexpected current client')
    require(hashlib.sha256(NEW.read_bytes()).hexdigest()==NEW_SHA,'unexpected staged client')
    require(not RULE.exists() and not RULE.is_symlink(),'existing rule')
    SAVE.mkdir(mode=0o700)
    run('/usr/bin/install','-m','0600',BIN,SAVE/'gpuq.previous')
    (SAVE/'acl').write_bytes(sp.check_output(['/usr/bin/getfacl','-p',*nodes]))
    run('/usr/bin/install','-d','-m','0755','/etc/gpuq')
    run('/usr/bin/install','-m','0644',LIB/RULE.name,RULE)
    run('/usr/bin/udevadm','control','--reload-rules')
    for node in nodes:
        run('/usr/bin/udevadm','trigger','--action=change','--settle',node)
        run('/usr/bin/setfacl','-b',node)
        run('/usr/bin/chown','root:gpuq-worker',node)
        run('/usr/bin/chmod','0660',node)
    # Any late opener blocks activation. Keep access closed; never kill or clear.
    require(drained(nodes),'late compute user; restricted, not admitted')
    for node in nodes:
        broker.protected(node,broker.grp.getgrnam('gpuq-worker').gr_gid)
    temp = BIN.with_name('.gpuq.service-install')
    run('/usr/bin/install','-m','0755',NEW,temp)
    os.replace(temp,BIN)
    fcntl.flock(legacy[0],fcntl.LOCK_UN)
    broker.ADMIT.touch(mode=0o600,exist_ok=False)
    try:
        run('/usr/bin/systemctl','start','gpuq-safety.service')
        require(broker.readiness()=='managed','safety service not ready')
        require(hashlib.sha256(BIN.read_bytes()).hexdigest()==NEW_SHA,'client verification failed')
    except BaseException:
        broker.ADMIT.unlink(missing_ok=True)
        raise
    print('CUTOVER ACTIVE; desktop render handles grandfathered',flush=True)
    return True


if __name__=='__main__':
    require(os.getuid()==0 and Path(__file__).parent==LIB,'requires root-owned installation')
    os.umask(0o077)
    nodes = [Path('/dev/kfd')]+[r for _,r in broker.hardware()]
    end = time.monotonic()+1200
    print('Waiting for natural drain of both queues and KFD',flush=True)
    while True:
        with contextlib.ExitStack() as stack:
            try:
                if migrate(nodes,stack):
                    break
            except BlockingIOError:
                if SAVE.exists():
                    raise
        require(time.monotonic()<end,'timed out without clearing reservations')
        time.sleep(2)
