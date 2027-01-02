#!/usr/bin/env python3
"""preflight_waiting.py: checks the kernel lists of our WAITING card jobs, read-only. For every waiting hy41 job: programs (ELF) and .hsaco files named in its
command, in the shell scripts it calls and in the folders it names. The program must hold the name of every kernel of its lane's hsaco_gates.txt that starts with
vj_hy41 (that is the compiled list; a name that is only used does not prove an entry) and of every kernel in the .hsaco files."""
import os, re, subprocess, sys
from pathlib import Path
R = Path('/srv/dev/projects/hy41-flash'); K = re.compile(rb'(vj_\w+)\.kd')
def paths(text, cwd):
    out = set()
    for w in re.findall(r'[\w./+-]+', text):
        for p in (Path(w), Path(cwd)/w):
            try:
                if p.is_absolute() and p.exists() and any(x in str(p.resolve()) for x in ('hy41',)): out.add(p.resolve())
            except OSError: pass
    return out
for pid in os.listdir('/proc'):
    if not pid.isdigit(): continue
    try: a = Path(f'/proc/{pid}/cmdline').read_bytes().decode(errors='replace').split('\0'); cwd = os.readlink(f'/proc/{pid}/cwd')
    except OSError: continue
    if 'run' not in a[:4] or '--purpose' not in a or not a[a.index('--purpose')+1].startswith('hy41-'): continue
    name = a[a.index('--purpose')+1]; lane = name.split('-')[1]; todo = paths(' '.join(a[a.index('--'):]), cwd); seen = set()
    dirs = {str(p) for p in todo if p.is_dir()} | {cwd}
    while todo:
        p = todo.pop()
        if p in seen: continue
        seen.add(p)
        if p.is_file() and p.stat().st_size < 60000 and p.suffix == '.sh':
            for d in list(dirs)+[str(p.parent)]: todo |= paths(p.read_text(errors='replace'), d) - seen
    for d in [p for p in seen if p.is_dir() and 'builds' in str(p)]: seen |= set(d.glob('*.hsaco')) | set((d/'mod').glob('*.hsaco'))
    for d in dirs:
        for w in re.findall(r'\./([\w.-]+)', ' '.join(a)):
            if (Path(d)/w).is_file(): seen.add(Path(d)/w)
    files = [p for p in seen if p.is_file() and p.stat().st_size < 80_000_000]
    elf = [p for p in files if p.suffix != '.hsaco' and p.open('rb').read(4) == b'\x7fELF']; mods = [p for p in files if p.suffix == '.hsaco']
    g = R/lane/'src/ops/kernels/hsaco_gates.txt'; listed = {l.split()[0] for l in g.open() if l.startswith('vj_hy41')} if g.is_file() else set()
    kern = {k.decode() for m in mods for k in K.findall(m.read_bytes())}
    print(f'{name}: programs {[p.name for p in elf]}, {len(mods)} kernel files, {len(kern)} kernels, {len(kern-listed)} not in the lane list {sorted(k for k in kern-listed if k.startswith("vj_hy41"))[:6]}')
    for e in elf:
        b = e.read_bytes(); ml = [k for k in listed if k.encode() not in b]; mk = [k for k in kern if k.encode() not in b]
        print(f'   {e.name}: list entries absent {len(ml)}/{len(listed)} {sorted(ml)[:5]}; kernels absent {len(mk)}/{len(kern)} {sorted(mk)[:6]}; linked {"BEFORE" if e.stat().st_mtime < g.stat().st_mtime else "after"} the last list change')
