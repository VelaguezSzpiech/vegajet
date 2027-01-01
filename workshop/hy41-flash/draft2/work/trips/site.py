# site.py HSACO TL...   trips of one wave of a mixing site up to its first send and to its end (functions of trips.py)
import re,sys
src=open('/srv/dev/projects/hy41-flash/draft2/work/trips/trips.py').read()
sys_argv=sys.argv; ns={}
exec(src[src.index("import os,re"):src.index("DUMP,MOD,OUT=")],ns); exec(src[src.index("def disasm"):src.index("cache={}")],ns)
txt=ns['disasm'](sys_argv[1])
for f in sys_argv[2:]:
    rows=[l.split() for l in open(f)]; lo=min(int(r[1],16) for r in rows); base=0 if lo in txt else lo-min(txt)
    g={}
    for r in rows: g.setdefault(int(r[0]),[]).append((int(r[1],16)-base,int(r[2])/1725,int(r[3])/1725))
    print(f,'groups',len(g))
    for k in sorted(g)[::max(1,len(g)//2)]:
        out=[]; last=0
        for a,s,e in g[k]:
            t=txt.get(a,'?')
            if e-s>.05 or 'barrier' in t or (t.startswith('global_store') and not out[-1:]==['send']): out.append('%.2f-%.2f %s'%(s,e,t[:46]))
        print(' group',k,'end %.2f'%max(r[2] for r in g[k])); print('   '+'\n   '.join(out[:26]))
