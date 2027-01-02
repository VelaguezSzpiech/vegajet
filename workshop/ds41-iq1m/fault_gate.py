#!/usr/bin/env python3
"""fault_gate.py check LANE CMD... | record LANE NAME T0 CMD...   (called by card.sh)
fault_gate.py release LANE NAME "cause"   (coordinator; approved by the user on 2026-12-25): only if the log of that run proves that none of its code ran on the cards: it was
refused by the card guard, or it stopped in the first upload before any kernel was loaded (start fault). Once per program file in 24 hours. List: FAULTS-RELEASED.tsv.
A program whose run caused a GPU page fault may not run again unchanged: on 2026-12-24 20:22 and 2026-12-25 01:01 such a fault ended in a reset of two
cards at once, the second time the PC froze. record: page faults of this program in the kernel log since T0 go to FAULTS.tsv. check: exit 1 when the same
program file (sha256) is listed and no kernel object (*.hsaco) beside it or named in the command is newer than the fault."""
import hashlib, os, re, subprocess, sys, time
from pathlib import Path
R = Path(os.environ.get('VJ_FAULT_ROOT') or Path(__file__).resolve().parent); F = R/'FAULTS.tsv'
def prog(cmd):
    for x in cmd:
        p = Path(x)
        if '=' not in x and p.is_file() and os.access(p, os.X_OK):
            with open(p, 'rb') as f:
                if f.read(4) == b'\x7fELF': return p.resolve()
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def objects(p, cmd):
    seen = set()
    for x in cmd:
        q = Path(x.split('=', 1)[-1])
        try:
            if q.suffix == '.hsaco' and q.is_file(): seen.add(q)
            elif q.is_dir(): seen |= set(q.glob('*.hsaco'))
        except OSError: pass
    for pat in ('*.hsaco', '*/*.hsaco', '*/*/*.hsaco'): seen |= set(p.parent.glob(pat))
    return seen
G = R/'FAULTS-RELEASED.tsv'
def rows(f): return [l.split('\t') for l in f.read_text().splitlines()] if f.exists() else []
def innocent(lane, name):
    f = R/lane/'work/cards'/f'{name}.log'; t = f.read_text(errors='replace') if f.is_file() else ''
    if 'CARD GUARD' in t and 'MEASURED' not in t and 'peak memory' not in t: return 'never started'
    if re.search(r'SDMA fence timeout .*rptr 0\)', t) and 'phase load_kernels_s=0.000' in t and 'phase work_s=0.000' in t and 'MEASURED load total_s' not in t: return 'start fault before any kernel'
mode, lane, a = sys.argv[1], sys.argv[2], sys.argv[3:]
if mode == 'release':
    name, why = a[0], ' '.join(' '.join(a[1:]).split())
    hit = [x for x in rows(F) if len(x) > 5 and x[1] == lane and x[2] == name]
    if not hit: sys.exit(f'NOT released: no fault of {name} of {lane} in {F.name}')
    w = innocent(lane, name)
    if not w: sys.exit('NOT released: the log does not prove that none of its code ran on the cards. Find the wrong address on the CPU and build again.')
    if len(why) < 30: sys.exit('NOT released: name the cause (30 characters or more)')
    if any(x[3] == hit[-1][3] and time.time()-float(x[0]) < 86400 for x in rows(G) if len(x) > 3): sys.exit('NOT released: this program was already released within the last 24 hours.')
    with open(G, 'a') as f: f.write('\t'.join([str(int(time.time())), lane, name, hit[-1][3], w, why])+'\n')
    print(f'released {name} of {lane}: {w}'); sys.exit(0)
free = {tuple(x[1:4]) for x in rows(G) if len(x) > 3}
if mode == 'check':
    p = prog(a)
    if not p or not F.exists(): sys.exit(0)
    s = sha(p); hit = [x for x in (l.split('\t') for l in F.read_text().splitlines()) if len(x) > 5 and x[3] == s and tuple(x[1:4]) not in free]
    if hit and not any(o.stat().st_mtime > float(hit[-1][0]) for o in objects(p, a)):
        h = hit[-1]; print(f'REFUSED: this program caused a memory fault on the cards in run {h[2]} of {h[1]} ({h[5]}). Such a fault froze the PC on 2026-12-25.\n'
            '  Find the wrong address on the CPU, correct it and build again; the unchanged program does not run.'); sys.exit(1)
else:
    name, t0, cmd = a[0], int(float(a[1])), a[2:]; p = prog(cmd)
    if not p: sys.exit(0)
    log = os.environ.get('VJ_FAULT_LOG'); t = open(log).read() if log else subprocess.run(['journalctl', '-k', '--no-pager', '-o', 'short', '--since', f'@{t0}'], capture_output=True, text=True).stdout
    L = t.splitlines(); c = re.escape(p.name[:15]); n = [i for i, l in enumerate(L) if re.search(rf'amdgpu .*Process {c} pid \d+', l)]
    if n and 'page fault' in t:
        d = ' | '.join(re.sub(r'.*amdgpu ', '', l).strip() for l in L[n[0]:n[0]+2])[:200].replace('\t', ' ')
        with open(F, 'a') as f: f.write('\t'.join([str(int(time.time())), lane, name, sha(p), str(p), d])+'\n')
        print(f'MEMORY FAULT on the cards by {p.name}: {d}. The unchanged program is blocked from now on; find the wrong address on the CPU.')
