import json,sys,glob,os
a,b=sys.argv[1:3]
for f in sorted(glob.glob(a+'/*.jsonl')):
    x,y=[[json.loads(l) for l in open(d+'/'+os.path.basename(f))] for d in (a,b)]; k=('name','groups','us','dram_b','instr','error')
    d=[(p.get('name'),p.get('us'),q.get('us'),q.get('error')) for p,q in zip(x,y) if any(p.get(z)!=q.get(z) for z in k)]
    v=[[l for l in open(e+'/'+os.path.basename(f)[:-6]+'.out',errors='replace') if 'MEASURED' in l or 'PASS' in l or 'FAIL' in l or 'rror' in l] for e in (a,b)]
    print(os.path.basename(f),len(x),len(y),'launches; different:',len(d),d[:4],'| output lines equal:',v[0]==v[1])
print(open(a+'/time.txt').read(),open(b+'/time.txt').read())
