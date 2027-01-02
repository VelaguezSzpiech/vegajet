# per group: start of compute, end of units, for the traced wave; plan cost
import re,sys,collections
ops={}
for l in open(sys.argv[1]):
    m=re.match(r'\s+(\S+)(.*?)// ([0-9A-F]+):',l)
    if m: ops[int(m[3],16)]=m[1]
D=collections.defaultdict(list)
for l in open(sys.argv[2]):
    a=l.split(); D[int(a[0])].append((int(a[1],16),float(a[2]),float(a[3])))
for g in list(D)[:int(sys.argv[3])]:
    R=D[g]; out=[]; last=None; n=0; t0=0
    for i,r in enumerate(R):
        o=ops.get(r[0],'')
        if o=='buffer_load_dwordx4' and ops.get(R[i-3][0])!='buffer_load_dwordx4' and (last is None or i-last>30):
            out.append(('load',int(r[1])))
        if o=='buffer_load_dwordx4': last=i
        if o=='global_store_dword' : out.append(('st',int(r[1])))
        if o=='s_barrier': out.append(('bar',int(r[1])))
    print(g,out[:40],'end',int(R[-1][2]))
