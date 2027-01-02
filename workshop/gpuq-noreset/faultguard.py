#!/usr/bin/python3 -I
"""Card fault guard for gpuq. Runs as root, follows the kernel log, and leaves notes in /var/lib/gpuq-faults that
worker.py checks before every card job (see refusal() there):
  hang.json          a card needs a full reset, which gpuq_noreset blocks: no card job until gpuq-card-reset has reset it alone
  lane-<name>.json   a test of this lane caused a page fault or hung a card: no card job for this lane until cleared
faultguard.py status | clear LANE --cause "what was wrong and what was changed" [--proof FILE] | clear hang --cause ...
Agents clear blocks themselves, without the owner. After a repeated fault within 24 hours the finding needs a proof
file (the output of a check without the cards) that is newer than the last fault."""
import argparse, json, os, re, sys, time
from pathlib import Path

DIR = Path('/var/lib/gpuq-faults')
PROJECTS = '/srv/dev/projects/'
BOOT = Path('/proc/sys/kernel/random/boot_id')
PROC = re.compile(r'amdgpu \S+\s+Process (\S+) pid (\d+)')
QRESET = re.compile(r'Queues reset on process (\S+) tid (\d+)')
JOB = re.compile(r'/gpuq-job-([1-7])-([0-9a-f]{32})\.service')
BLOCKED = 'gpuq_noreset: FULL CARD RESET BLOCKED'


def lane(cwd, env):
    """Same rule as in worker.py: project/lane below /srv/dev/projects, otherwise the folder itself."""
    parts = cwd[len(PROJECTS):].split('/') if cwd.startswith(PROJECTS) else [cwd]
    if env.get('VJ_LANE') and len(parts) >= 1 and cwd.startswith(PROJECTS):
        parts = [parts[0], env['VJ_LANE']]
    return re.sub(r'[^A-Za-z0-9_.-]+', '@', '/'.join(parts[:2])).strip('@')[:120] or 'unknown'


def write(name, data):
    tmp = DIR / f'.{name}.tmp'
    tmp.write_text(json.dumps(data) + '\n')
    os.chmod(tmp, 0o644)
    os.replace(tmp, DIR / name)


def read(name):
    try:
        return json.loads((DIR / name).read_text())
    except (OSError, ValueError):
        return {}


def job_of(pid, proc=Path('/proc')):
    """(job id, lane) of a process that runs inside a gpuq job, else None."""
    p = proc / str(pid)
    try:
        m = JOB.search((p / 'cgroup').read_text())
        if not m:
            return None
        env = dict(kv.split('=', 1) for kv in (p / 'environ').read_bytes().decode(errors='replace').split('\0') if '=' in kv)
        return m[2], lane(os.readlink(p / 'cwd'), env)
    except OSError:
        return None


def fault(line, find=job_of, now=None):
    """Handle one kernel line. Returns what was written, for the log and the tests."""
    now = now or time.time()
    if BLOCKED in line:
        if read('hang.json').get('boot') == BOOT.read_text().strip():
            return None
        write('hang.json', dict(boot=BOOT.read_text().strip(), at=now))
        return 'hang: all card jobs stopped, gpuq-card-reset.path starts the reset of that card'
    m = PROC.search(line) or QRESET.search(line)
    j = m and find(int(m[2]))
    if not j:
        return None
    name = f'lane-{j[1]}.json'
    old = read(name)
    if j[0] in [f['job'] for f in old.get('faults', [])]:
        return None
    faults = [f for f in old.get('faults', []) if now - f['at'] < 86400] + [dict(job=j[0], at=now, program=m[1])]
    write(name, dict(lane=j[1], blocked=True, repeat=len(faults) > 1, faults=faults,
                     cleared=old.get('cleared', [])[-20:]))
    return f'lane {j[1]} blocked after a card fault in {m[1]} (job {j[0][:8]}, {len(faults)} in 24 h)'


def follow():
    DIR.mkdir(mode=0o755, exist_ok=True)
    fd = os.open('/dev/kmsg', os.O_RDONLY)
    os.lseek(fd, 0, os.SEEK_END)
    while True:
        try:
            line = os.read(fd, 8192).decode(errors='replace')
        except BrokenPipeError:             # lines were overwritten before they were read
            continue
        try:
            done = fault(line)
        except Exception as e:
            done = f'could not handle: {e}: {line[:200]}'
        if done:
            print(done, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='do', required=True)
    sub.add_parser('follow'); sub.add_parser('status')
    c = sub.add_parser('clear'); c.add_argument('lane'); c.add_argument('--cause', required=True); c.add_argument('--proof')
    a = ap.parse_args()
    if a.do == 'follow':
        return follow()
    if a.do == 'status':
        h = read('hang.json')
        if h.get('boot') == BOOT.read_text().strip():
            print('STOPPED: a card hangs. gpuq-card-reset resets it by itself; state: gpuq-card-reset --status')
        for p in sorted(DIR.glob('lane-*.json')):
            d = read(p.name); print(d.get('lane'), 'BLOCKED' if d.get('blocked') else 'open', 'proof needed' if d.get('repeat') else '', d.get('faults'), 'earlier findings:', d.get('cleared', []))
        return
    if not clear(a.lane, a.cause.strip(), a.proof):
        print('cleared', a.lane)


def clear(name, cause, proof=None):
    if len(cause) < 40:
        sys.exit('--cause needs at least 40 characters: what was wrong and what was changed')
    if name == 'hang':
        d = read('hang.json')
        if d.get('boot') != BOOT.read_text().strip():
            sys.exit('no card hang is noted')
        write('hang.json', dict(at=d.get('at'), cleared=dict(at=time.time(), cause=cause)))
        return
    d = read(f'lane-{name}.json')
    if not d.get('blocked'):
        sys.exit('this lane is not blocked')
    if cause in [c['cause'] for c in d.get('cleared', [])]:
        sys.exit('the lane faulted again after this same finding, so it was not the cause')
    if d.get('repeat'):
        try:
            st = os.stat(proof or '')
        except OSError:
            sys.exit('repeated card fault: add --proof FILE, the output of a check without the cards that shows the fix')
        if not st.st_size or st.st_mtime < d['faults'][-1]['at']:
            sys.exit('the proof file is empty or older than the last fault')
    d.update(blocked=False, cleared=d.get('cleared', []) + [dict(at=time.time(), cause=cause, proof=proof)])
    write(f'lane-{name}.json', d)


if __name__ == '__main__':
    main()
