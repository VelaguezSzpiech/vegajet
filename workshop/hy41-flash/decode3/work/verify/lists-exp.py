"""lists-exp.py LIST OUT   code list with the tails @exp: expert down -> ffn_out of 2, 3, 4 rows; gate/up -> its expert down; launch two before ffn_first -> ffn_first. Nothing else changes; 8 blocks of 4 KB at most (core/kfd_code_pack.hpp)."""
import sys,glob,subprocess
H='vj_hy41_'; size={}
for f in glob.glob('/srv/dev-bulk/builds/hy41/decode3/walk8/mod/*.hsaco'):
    for l in subprocess.run(['readelf','-sW',f],capture_output=True,text=True).stdout.splitlines():
        p=l.split()
        if len(p)==8 and p[3]=='FUNC': size[p[7]]=int(p[2],0)
L=[l.split() for l in open(sys.argv[1])]; names={l[1] for l in L}; out=[]
for w,k,n,t in L:
    s=k.replace(H,''); t0=(w,t); t=t.split(',')
    if s.startswith('down_rt') or s.startswith('down_rows'): t=[H+f'rows_lane8_k{i}' for i in (2,3,4)]
    elif s.startswith('gu_s64_rows'): t=t[:1] if sum((size[x]+4095)//4096 for x in t)>8 else t
    elif s.startswith(('rows_q8s16_k','rows_q8s8_k')): t=t+[H+('split_first2_walk2' if s[-1]=='2' else 'split_first2_walk4')]
    else: out.append((w,k,n,t0[1])); continue
    b=sum((size[x]+4095)//4096 for x in t); assert all(x in names for x in t) and len(t)<=6 and 2<=b<=8 and int(n)>=240,(k,t,b)
    out.append(('SPREAD',k,n,','.join(t))); print(k,n,'waves',b,'blocks',','.join(x[8:] for x in t))
open(sys.argv[2],'w').write('\n'.join(map(' '.join,out))+'\n')
