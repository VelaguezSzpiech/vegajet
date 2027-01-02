# order_mut.py DUMP : takes one kind of wait out of a clean dump; order_check.py must refuse every one
import re,subprocess,sys
L=open(sys.argv[1]).read().split('\n'); C=[l.split('\t') for l in L]; bad=0
f=[x.split('#')[0] for c in C if c[1:2]==['cut_pack'] for x in c[3].split(',') if x[0]=='f'][0]; q=int(f[1:],16) # flag of the queries, slot 8
for name,va in (('queries',q),('pack of card 1',q+64),('pack of card 2',q+128),('selection',q-128)):
    n=0; out=[]
    for c in C:
        c=list(c)
        if len(c)==7:
            w=[x for x in c[3].split(',') if not x.startswith('f%x#'%va)]; n+=len(w)!=len(c[3].split(',')); c[3]=','.join(w) or '-'
        out.append('\t'.join(c))
    open('tmp/lo/mut.tsv','w').write('\n'.join(out))
    r=subprocess.run(['python3','-I','../../gate/order_check.py','tmp/lo/mut.tsv'],capture_output=True,text=True); t=r.stdout.split('\n')[0]
    ok=n>0 and r.returncode!=0; bad+=not ok; print('PASS' if ok else 'FAIL',f'without the wait for the {name} ({n} launches): {t[:120]}')
sys.exit(bad!=0)
