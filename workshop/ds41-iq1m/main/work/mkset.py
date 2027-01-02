#!/usr/bin/env python3
"""mkset.py NEW BASE DIR...: kernel set NEW = BASE plus every object in the DIRs that differs from BASE; rewrites SHA256SUMS."""
import hashlib,shutil,sys
from pathlib import Path
new,base,*dirs=map(Path,sys.argv[1:]); shutil.copytree(base,new); src={}
for d in dirs:
    for f in d.glob('*.hsaco'):
        old=base/f.name
        if old.exists() and old.read_bytes()==f.read_bytes(): continue
        if f.name in src: sys.exit(f'{f.name} changed in {src[f.name]} and {d}')
        src[f.name]=d; shutil.copy(f,new/f.name); print('changed' if old.exists() else 'NEW',f.name,'from',d)
names=[l.split()[2] for l in (base/'SHA256SUMS').read_text().splitlines()]; names+=[n for n in src if n not in names]
(new/'SHA256SUMS').write_text(''.join(f"{hashlib.sha256((new/n).read_bytes()).hexdigest()} {(new/n).stat().st_size} {n}\n" for n in names))
