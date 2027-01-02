# gates_inc.py hsaco_gates.txt > hsaco_gates.inc : same rule as CMakeLists.txt l.30-57, without a CMake tree
import re,sys
seen=set(); out=''
for line in open(sys.argv[1]):
    line=line.strip()
    if not line or line[0]=='#': continue
    m=re.match(r'^([A-Za-z0-9_]+)[ \t]+(stream|tiled)([ \t]+([0-9]+))?$',line)
    if not m or m[1] in seen: sys.exit('bad or double line: '+line)
    seen.add(m[1]); out+='    {"%s", KernelClass::%s, %su},\n'%(m[1],m[2].capitalize(),m[4] or 0)
sys.stdout.write(out)
