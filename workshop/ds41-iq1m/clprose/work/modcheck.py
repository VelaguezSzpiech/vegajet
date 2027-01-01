"""modcheck.py GOOD_LOG BINARY FOLDER...: every module that a finished run of the same staging loaded must be in FOLDER with the same sha256;
and every six-row/flow module name inside BINARY that exists in no folder is printed. Exit 1 on a missing or changed file."""
import sys,re,hashlib,os
log,binary,*dirs=sys.argv[1:]; need={}
for m in re.finditer(r'hsaco manifest ok: \((\S+\.hsaco), ([0-9a-f]+)',open(log,errors='replace').read()): need[os.path.basename(m[1])]=m[2]
have={}
for d in dirs:
    for f in os.listdir(d):
        if f.endswith('.hsaco'): have.setdefault(f,set()).add(hashlib.sha256(open(os.path.join(d,f),'rb').read()).hexdigest())
bad=[f for f,h in need.items() if not any(x.startswith(h) or h.startswith(x) for x in have.get(f,()))]
names={x.decode() for x in re.findall(rb'vj_[a-z0-9_]+\.hsaco',open(binary,'rb').read())}
print(f'modules loaded by the reference run {len(need)}, missing or changed {bad}; named in the program but in no folder: {sorted(names-set(have))}')
sys.exit(bool(bad) or len(need)<50)
