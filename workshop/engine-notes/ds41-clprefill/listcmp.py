"""two launch lists: every address becomes its order of appearance; names, queues, waits, signals, sizes and shared ranges must agree"""
import sys,re
def norm(f):
    seen={}; out=[]
    for l in open(f):
        c=l.rstrip('\n').split('\t')
        for i in (2,3,4):      # flags in host memory: f<address>#<value>
            if len(c)>i: c[i]=re.sub(r'f([0-9a-f]{6,})#',lambda m:f"f{seen.setdefault(('f',m[1]),len(seen))}#",c[i])
        for i in (5,6):
            if len(c)>i and c[i]!='-':
                v=[]
                for x in c[i].split(','):
                    k,r=x.split(':')[:2]; a,b=r.split('-'); v.append(f'{k}:{seen.setdefault((k,a),len(seen))}+{int(b,16)-int(a,16)}')
                c[i]=','.join(v)
        out.append(c)
    return out
raw=open(sys.argv[1]).read()==open(sys.argv[2]).read(); a,b=norm(sys.argv[1]),norm(sys.argv[2]); same=bool(a) and a==b
print('PASS' if same else 'FAIL','byte-identical' if raw else 'same up to addresses' if same else f'{sum(x!=y for x,y in zip(a,b))} of {len(a)} lines differ, {len(b)} lines'); sys.exit(not same)
