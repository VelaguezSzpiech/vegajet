#!/usr/bin/env python3
"""packlist.py OUT ROWOPTS   code list for one @k4 arm: kernels of the pass with 4 rows in order of use, then those only 3, 2 and 1 rows need. Uses tools/hy41_icache.py."""
import subprocess, sys
B='/srv/dev-bulk/builds/hy41/draft2'; T=B+'/list/test_rows'; S='ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64'
out,opts=sys.argv[1:]; seen=set(); body=[]; tail=[]
for k in '4321':
    u=[l.split(' | ') for l in subprocess.run([T,S,k,opts],capture_output=True,text=True,check=True).stdout.split('\n') if l.startswith('USE')]; assert len(u)>300,(k,len(u))
    lst=f'{out}.l{k}'
    with open(lst,'w') as f:
        for a in u: h=a[0].split(); f.write(f"L {a[2].split()[-1]} {h[1]} {a[1].replace(' ','_')} {h[2]} 1 64\n")
    log=subprocess.run(['python3','-B','tools/hy41_icache.py',B+'/eng9/mod',lst,'--emit',f'{out}.raw{k}'],capture_output=True,text=True,check=True).stdout.split('\n'); print(k,[l for l in log if l.startswith('all:')][0])
    for l in open(f'{out}.raw{k}'):
        n=l.split()[1]
        if n in seen: continue
        seen.add(n); (tail if n.startswith('vj_hy41_split_') else body).append(l)
open(out,'w').writelines(body+tail); print(out,len(body),'+',len(tail))
