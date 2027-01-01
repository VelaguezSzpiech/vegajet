import numpy as np, re
E='/srv/dev-bulk/builds/hy41/draft2/ev'; R='/srv/dev/projects/hy41-flash'
log=open(f'{R}/draft2/work/cards/climb91.log').read()
def full(t):
    out=[int(x) for x in re.search(rf'case {t}: \d+ tokens in, out: ([\d ]+)',log)[1].split()]
    nin=int(re.search(rf'case {t}: (\d+) tokens in, out',log)[1])
    g=np.fromfile(f'{R}/ref/work/golden/{t}.i32',np.int32)
    return [int(x) for x in g[:nin]]+out, nin
def npz(t):
    F,nin=full(t); z=np.load(f'{E}/base7_{t}.npz')
    D={int(a):(list(map(int,z['tokens'][i][:3])), list(map(float,z['conf'][i][:3]))) for i,a in enumerate(z['anchors'])}
    return F,nin,D
def loop(f,t):
    F,nin=full(t); L=open(f'{R}/draft/work/cards/{f}.log').read()
    D={}
    for a,b,d in re.findall(rf'^DRAFT case={t} a=(\d+) bonus=(\d+) accepted=\d+ whole=\d us=\d+ d=(\S+)',L,re.M):
        p=[x.split(':') for x in d.split(',')]
        D[int(a)]=([int(x[0]) for x in p],[float(x[1]) for x in p])
    return F,nin,D
