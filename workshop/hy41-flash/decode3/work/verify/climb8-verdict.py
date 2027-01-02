"""climb8-verdict.py LOG   the rules of climb8, fixed before the run: each part against the arm before it, forwards (entry 1..3) and backwards (4..6), code and en."""
import re,sys
r={};v={};o={};bad=[]
for l in open(sys.argv[1],errors='replace'):
    m=re.match(r'MEASURED SPEC .*?mean us a round: (\d+).*?verify pass (?:with host )?(\d+)',l); 
    e=re.search(r'entry (\d+)',l); c=re.search(r'case (\w+)',l)
    m1=re.match(r'MEASURED ROWS entry (\d+) .* case (\w+) rows 1, NEW tokens: \d+ passes, median ([\d.]+)',l)
    if m1: o[int(m1[1]),m1[2]]=float(m1[3])
    x=re.match(r'EXACT case (\w+), .* (\d+) of (\d+) best logits differ',l)
    if x and int(x[2]): bad.append(l.strip()[:60]+' ... '+x[2]+' of '+x[3])
    if m: r.setdefault('n',[]).append((int(m[1]),int(m[2])))
S=r.get('n',[]); order=[(e,c) for e in range(8) for c in('code','en')]; print('SPEC lines',len(S),'(16 expected)')
if len(S)==16:
    for k,(a,b) in zip(order,S): r[k],v[k]=a,b
    for n,new,old,back,bold in (('@site6',1,0,6,7),('@walk8',2,1,5,6),('@oneplain',3,2,4,5)):
        for t,(d,limit) in {'@site6':{'round':(r,-30)},'@walk8':{'verify':(v,-20)},'@oneplain':{'one row':(o,-80),'round':(r,20)}}[n].items():
            g=lambda e,c:d.get((e,c),float('nan')); z=[g(new,c)-g(old,c) for c in('code','en')]+[g(back,c)-g(bold,c) for c in('code','en')]
            print(n,t,[f'{q:.0f}' for q in z],'limit',limit,'KEEP' if all(q<=limit for q in z) else 'FAIL')
print('tokens or logits that differ:',bad or 'none')
