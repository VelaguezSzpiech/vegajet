"""Read-only post-cutover check. No GPU device is opened or workload submitted."""
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys

sys.path.insert(0,'/usr/local/libexec/gpuq')
import broker


def require(ok,message):
    if not ok:
        raise RuntimeError(message)


def check():
    cli = Path('/usr/local/bin/gpuq')
    require(hashlib.sha256(cli.read_bytes()).hexdigest()=='bae26ecc048bdf4c05c589cb33a87f5d140eb5db914c7bfb690db743a0666e3e','client mismatch')
    require(broker.readiness()=='managed','admission closed')
    state = json.loads(sp.check_output([cli,'status'],timeout=10))
    require(state['mode']=='managed','broker unavailable')
    paths = ['/dev/kfd']+[str(r) for _,r in broker.hardware()]
    result = sp.run(['/usr/bin/setpriv','--reuid=user','--regid=user','--init-groups','--no-new-privs',
                     '/usr/bin/python3','-I','-c','import os,sys;sys.exit(any(os.access(p,os.R_OK) or os.access(p,os.W_OK) for p in sys.argv[1:]))',*paths],timeout=10)
    require(result.returncode==0,'ordinary device permissions not closed')
    active = {f"0::/system.slice/gpuq-job-{r['mask']}-{r['id']}.service" for r in state['jobs'] if r['state']=='reserved'}
    clients = sp.run(['/usr/bin/fuser',*paths],capture_output=True,timeout=10)
    require((clients.returncode==0 and clients.stdout) or (clients.returncode==1 and not clients.stdout and not clients.stderr),'cannot enumerate device holders')
    pending = []
    for number in clients.stdout.split():
        pid = int(number)
        proc = Path('/proc',str(pid))
        if (proc/'cgroup').read_text().strip() not in active:
            if pid in (143918,150468) and (proc/'comm').read_text().strip()=='Hermes':
                pending.append(pid)
            else:
                raise RuntimeError('unmanaged device holder '+str(pid))
    if pending:
        print('PENDING: existing desktop handles',pending,flush=True)
        return 2
    print('PASS: GPUQ managed; ordinary access denied and no unmanaged KFD/MI50 render handles')
    return 0


if __name__=='__main__':
    try:
        sys.exit(check())
    except Exception as e:
        print('FAIL:',e,file=sys.stderr)
        sys.exit(255)
