import re,sys,random,subprocess
src=open('main/work/cards/a1-p16.log',errors='replace').read().split('\n'); random.seed(1)
def win(n,r,l,fn):
    o=[]
    for x in src:
        a=re.match(r'WINF (\d+) r(\d+) n(\d+) p16 ([0-9a-f]+)',x)
        if a and (int(a[3]),int(a[2]),int(a[1]))==(n,r,l):
            b=bytearray.fromhex(a[4]); fn(b); x=x[:a.start(4)]+b.hex()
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
cases={'row5 L18: 40 values one step':(win(6,5,18,step(40,1)),1),
 'unchanged':(src,0),
 'row0 L5: 3 values by one step':(win(6,0,5,step(3,1)),1),
 'row5 L18: 3 values by two steps':(win(6,5,18,step(3,2)),1),
 'row5 L10 (before any flip): 13 values one step':(win(6,5,10,step(13,1)),1),
 'row5 L18: scale bytes':(win(6,5,18,lambda b:b.__setitem__(515,b[515]^1)),1),
 'row5 L18: 100 values one step':(win(6,5,18,step(100,1)),1),
 'row5 L18: 300 values one step':(win(6,5,18,step(300,1)),1),
 'row5 wrong experts L37-39':(routes(6,5,{37,38,39}),1)}
for k,(t,want) in cases.items():
    open(sys.argv[1]+'/m.log','w').write('\n'.join(t))
    p=subprocess.run([sys.executable,'-I',sys.argv[2],sys.argv[1]+'/m.log','16'],capture_output=True,text=True)
    print('ok  ' if (p.returncode!=0)==bool(want) else 'MISSED',k,'->',p.stdout.split('\n')[-2])
