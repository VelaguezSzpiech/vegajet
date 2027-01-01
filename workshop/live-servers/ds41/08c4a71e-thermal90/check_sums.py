#!/usr/bin/env python3
"""check_sums.py BUNDLE: every kernel file against the bundle's own SHA256SUMS (hash size name), as the engine does at a real start; the dry run does not"""
import hashlib,sys; from pathlib import Path
B=Path(sys.argv[1]); bad=[]; L=[l.split() for l in (B/'SHA256SUMS').read_text().splitlines() if l.strip()]
for h,n,f in L:
    p=B/f
    if not p.is_file(): bad.append(f+': missing')
    elif (d:=p.read_bytes()) is not None and (len(d)!=int(n) or hashlib.sha256(d).hexdigest()!=h): bad.append(f+': size or hash differs')
extra=sorted({str(p.relative_to(B)) for p in B.rglob('*.hsaco')}-{l[2] for l in L})
print('bundle sums:','PASS' if L and not bad else 'FAIL',len(L),'files',*bad[:5],'| not listed:',len(extra),*extra[:3]); sys.exit(bool(bad) or not L)
