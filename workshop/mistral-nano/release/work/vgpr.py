import re,subprocess,sys
import os; RE=sys.argv[1]; ALL=os.environ.get("MIN","48")
for f in sys.argv[2:]:
    t=subprocess.run([RE,'--notes','--wide',f],capture_output=True,text=True).stdout
    for b in re.split(r'\n\s+- (?=\.a)',t):
        v=re.search(r'\.vgpr_count:\s+(\d+)',b); s=re.search(r'\.symbol:\s+(\S+)',b); p=re.search(r'\.private_segment_fixed_size:\s+(\d+)',b)
        if v and (int(v[1])>int(ALL) or p and int(p[1])): print(f.split('/')[-1],s[1] if s else '?',v[1],'private',p and p[1])
