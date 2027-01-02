"""gu_layers.py LOG..  gate/up stamps by layer and card"""
import re,sys,collections
for f in sys.argv[1:]:
    b=collections.defaultdict(dict)
    for l in open(f,errors='replace'):
        m=re.match(r'MRI layer=(-?\d+) part=expert_gate/up card=(\d) us=([\d.]+)',l)
        if m: b[int(m[1])].setdefault(int(m[2]),float(m[3]))
    if len(b)<30: continue
    print('==',f)
    for lo,hi,n in((1,5,'IQ2_XXS'),(6,14,'IQ2_S'),(15,15,'mixed'),(16,18,'IQ3_XXS'),(19,29,'IQ3_S'),(30,41,'IQ4_XS')):
        print('  %-8s'%n,' | '.join('card %d: '%c+' '.join('%.1f'%b[l][c] for l in range(lo,hi+1) if c in b[l])+'  mean %.2f'%(sum(b[l][c] for l in range(lo,hi+1) if c in b[l])/max(1,sum(c in b[l] for l in range(lo,hi+1)))) for c in range(3)))
