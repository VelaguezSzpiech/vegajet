import re,sys,random,subprocess
src=open('main/work/cards/a1-p16.log',errors='replace').read().split('\n'); random.seed(1)
def win(n,r,l,fn):
    # Use the same corruption on every repetition to exercise the scalar
    # comparison, not just the earlier repeatability check.
    o=[]; corrupt=None
    for x in src:
        a=re.match(r'WINF (\d+) r(\d+) n(\d+) p16 ([0-9a-f]+)',x)
        if a and (int(a[3]),int(a[2]),int(a[1]))==(n,r,l):
            if corrupt is None:
                b=bytearray.fromhex(a[4]); fn(b); corrupt=b.hex()
            x=x[:a.start(4)]+corrupt
        o.append(x)
    return o
def step(k,s):
    def f(b):
        for i in random.sample([i for i in range(512) if 8<(b[i]&127)<118],k): b[i]+=s*random.choice([-1,1])
    return f
def routes(n,r,ls):
    o=[]
    for x in src:
        a=re.match(r'FLOWL (\d+) r(\d+) n(\d+) p16 ',x)
        if a and int(a[3])==n and int(a[2])==r and int(a[1]) in ls: x=x[:a.end()]+re.sub(r'(\d+):',lambda m:f'{(int(m[1])+7)%384}:',x[a.end():])
        o.append(x)
    return o
def first_only(tag, replace):
    out=src.copy()
    i=next(i for i,x in enumerate(src) if x.startswith(tag))
    out[i]=replace(src[i])
    return out
cases={'row5 L18: 40 values one step':(win(6,5,18,step(40,1)),1),
 'unchanged':(src,0),
 'legacy absolute chain position':([re.sub(r'^WINF (\d+) r(\d+) n(\d+) p16 ',lambda a:f'FLOWW {a[1]} r{a[2]} n{a[3]} p{16+int(a[2])} ',x) for x in src],0),
 'first repetition corrupt, later clean':(first_only('WINF 0 r0 n1 p16 ',lambda x:x[:-12]+'00'*6),1),
 'first repetition bad route':(first_only('FLOWL 0 r0 n1 p16 ',lambda x:re.sub(r':\S+',':42',x,count=1)),1),
 'nonfinite route after flip':([re.sub(r':\S+',':nan',x,count=1) if x.startswith('FLOWL 39 ') else x for x in src],1),
 'no flow windows':([x for x in src if not x.startswith('WINF ')],1),
 'row5 missing late window':([x for x in src if not x.startswith('WINF 39 r5 n6 ')],1),
 'row5 missing late route':([x for x in src if not x.startswith('FLOWL 39 r5 n6 ')],1),
 'missing late scalar window':([x for x in src if not x.startswith('WIN1 39 p21 ')],1),
 'missing late scalar route':([x for x in src if not x.startswith('M1L 39 ')],1),
 'row0 L5: 3 values by one step':(win(6,0,5,step(3,1)),1),
 'row5 L18: 3 values by two steps':(win(6,5,18,step(3,2)),1),
 'row5 L10 (before any flip): 13 values one step':(win(6,5,10,step(13,1)),1),
 'row5 L18: scale bytes':(win(6,5,18,lambda b:b.__setitem__(515,b[515]^1)),1),
 'row5 L18: 100 values one step':(win(6,5,18,step(100,1)),1),
 'row5 L18: 300 values one step':(win(6,5,18,step(300,1)),1),
 'row5 wrong experts L37-39':(routes(6,5,{37,38,39}),1)}
failed=False
for k,(t,want) in cases.items():
    open(sys.argv[1]+'/m.log','w').write('\n'.join(t))
    p=subprocess.run([sys.executable,'-I',sys.argv[2],sys.argv[1]+'/m.log','16'],capture_output=True,text=True)
    ok=p.returncode==want and ('PARITY FAIL' if want else 'PARITY PASS') in p.stdout
    failed |= not ok
    print('ok  ' if ok else 'MISSED',k,'->',(p.stdout or p.stderr).splitlines()[-1])
sys.exit(failed)
