# writes the gate table of the probe build from ops/kernels/hsaco_gates.txt
import re
o=[]
for l in open('/srv/dev/projects/hy41-flash/kexp/src/ops/kernels/hsaco_gates.txt'):
    m=re.match(r'^([A-Za-z0-9_]+)\s+(stream|tiled)(?:\s+(\d+))?\s*$',l)
    if m: o.append('    {"%s", KernelClass::%s, %su},\n'%(m[1],m[2].capitalize(),m[3] or 0))
open('/srv/dev-bulk/builds/hy41/kexp/core/generated/hsaco_gates.inc','w').writelines(o)
