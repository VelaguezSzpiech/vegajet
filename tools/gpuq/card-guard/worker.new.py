"""Fixed entry point run by PID 1 with the submitting UID and a device allowlist."""
import json
import os
import re
import select
import signal
import socket
import subprocess
import sys


FAULTS = '/var/lib/gpuq-faults/'


def refusal(cwd, env):
    """Why this job may not use a card, or None. Notes come from ../gpuq-noreset/faultguard.py, same lane rule."""
    def note(name):
        try:
            with open(FAULTS+name) as f:
                return json.load(f)
        except FileNotFoundError:
            return {}
    with open('/proc/sys/kernel/random/boot_id') as f:
        if note('hang.json').get('boot') == f.read().strip():
            return ('CARD GUARD: a card hangs and is being reset alone by gpuq-card-reset. No card job until then. '
                    'State: gpuq-card-reset --status, see /etc/workstation/GPUQ.md, card fault guard.')
    root = '/srv/dev/projects/'
    parts = cwd[len(root):].split('/') if cwd.startswith(root) else [cwd]
    if env.get('VJ_LANE') and cwd.startswith(root):
        parts = [parts[0], env['VJ_LANE']]
    name = re.sub(r'[^A-Za-z0-9_.-]+','@','/'.join(parts[:2])).strip('@')[:120] or 'unknown'
    if note('lane-'+name+'.json').get('blocked'):
        return ('CARD GUARD: '+name+' is blocked, one of its tests caused a card fault. Find the cause without the cards, '
                'then see /etc/workstation/GPUQ.md, card fault guard')


def main():
    if os.getuid()==0 or os.geteuid()==0:
        raise SystemExit('refusing root worker')
    key,cards,limit,mode = sys.argv[1:]
    if mode=='managed':
        # Check the effective cgroup/Unix access matrix before receiving any user payload.
        from pathlib import Path
        devices = sorted((p.resolve().name, '/dev/dri/'+p.parent.name)
                         for p in Path('/sys/class/drm').glob('renderD*/device')
                         if (p/'vendor').read_text().strip()=='0x1002')
        allowed = [str(i) for i,(_,path) in enumerate(devices) if os.access(path,os.R_OK|os.W_OK)]
        if len(devices)!=3 or allowed!=cards.split(',') or not os.access('/dev/kfd',os.R_OK|os.W_OK):
            raise SystemExit('device policy mismatch')
    with socket.socket(fileno=0) as control:
        control.settimeout(10)
        control.sendall(b'R')
        data, fds, flags, _ = socket.recv_fds(control,1,1)
        if data != b'G' or len(fds)!=1 or flags & socket.MSG_CTRUNC:
            raise SystemExit('no launch grant')
        conn = socket.socket(fileno=fds[0])
    # Keep fd 0 occupied before receiving the user's stdio descriptors.
    null = os.open('/dev/null',os.O_RDONLY)
    with conn:
        conn.settimeout(10)
        conn.sendall(b'{"ready":true}\n')
        tag, stdio, flags, _ = socket.recv_fds(conn,1,3)
        if tag!=b'F' or len(stdio)!=3 or flags & socket.MSG_CTRUNC:
            raise SystemExit('invalid stdio')
        with conn.makefile('rb') as f:
            size = int.from_bytes(f.read(4),'big')
            if not 0<size<=4194304:
                raise SystemExit('bad launch packet')
            cmd,cwd,env,*options = json.loads(f.read(size))
            attached = options == [True]
        stop = refusal(os.path.realpath(cwd),env) if mode=='managed' or 'GUARD_TEST' in env else None
        if stop:
            conn.sendall(json.dumps({'error':stop}).encode()+b'\n')
            return
        env = {k:v for k,v in env.items() if not k.startswith(('GPUQ_', 'LISTEN_', 'NOTIFY_SOCKET'))}
        # KFD and VegaJet use machine indices. ROCr enumerates only accessible
        # render nodes, and HIP and vLLM index that reduced set again.
        local = ','.join(str(i) for i in range(len(cards.split(','))))
        env.update(GPUQ_JOB_ID=key,GPUQ_CARDS=cards,GPUQ_MAX_SEC=limit,
                   GPUQ_EXCLUSIVE=str(int(cards=='0,1,2')),ROCR_VISIBLE_DEVICES=local,
                   HIP_VISIBLE_DEVICES=local,CUDA_VISIBLE_DEVICES=local,VJ_GPU_DEVICES=cards)
        try:
            child = subprocess.Popen(cmd,cwd=cwd,env=env,stdin=stdio[0],stdout=stdio[1],stderr=stdio[2],
                                     start_new_session=attached)
        except (OSError,ValueError) as e:
            conn.sendall(json.dumps({'error':str(e)}).encode()+b'\n')
            return
        finally:
            for fd in stdio:
                os.close(fd)
        if attached:
            # pidfd pins the foreground process. Never release the reservation
            # based on this socket, or signal an unrelated process group.
            pidfd = os.pidfd_open(child.pid)
            try:
                readable,_,_ = select.select([conn,pidfd],[],[])
                if conn in readable and pidfd not in readable:
                    try:
                        os.killpg(child.pid,signal.SIGINT)
                    except ProcessLookupError:
                        pass
            finally:
                os.close(pidfd)
        code = child.wait()
        try:
            conn.sendall(json.dumps({'exit':code if code>=0 else 128-code}).encode()+b'\n')
        except OSError:
            pass


if __name__=='__main__':
    main()
