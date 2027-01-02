"""tl.py DUMP MODS LAYER KERNEL [WAVE] [par]   where one wave of the slowest and of the median group waits (stalls over 0.05 us), real list, card 0; name=NEW runs another build in place"""
import os,re,sys
import real; from real import *
src=open('/srv/dev/projects/hy41-flash/draft2/work/trips/trips.py').read(); ns={}
exec(src[src.index("import os,re"):src.index("DUMP,MOD,OUT=")],ns); exec(src[src.index("def disasm"):src.index("cache={}")],ns)
d,m,l,k=sys.argv[1:5]; w=sys.argv[5] if len(sys.argv)>5 else '0'; new=os.environ.get('NEW',k); mods=m.split(','); fn=load(mods)
path={}
for q in mods:
    for f in sorted(glob.glob(q+'/*.hsaco')) if os.path.isdir(q) else [q]:
        for n in isa.Code(f).kd: path[n]=f
M=Mem(d); order=['vj_hy41_engram_rows_t','vj_hy41_site_en_kv','vj_hy41_site_en_mix','vj_hy41_site_engram']; names={k:new}
orig=M.launch
def hook(fn_,r,par=None,name=None):
    if r[2]==k and r[0]==0: os.environ['SIM_TL']='/srv/dev-bulk/builds/hy41/decode3/en2/tl'; os.environ['SIM_TLW']=w
    f=orig(fn_,r,par,name); os.environ.pop('SIM_TL',None); return f
M.launch=hook
r=block(M,fn,int(l),(0,),names=names); print(new,r[0])
txt=ns['disasm'](path[new])
f=sorted(glob.glob('/srv/dev-bulk/builds/hy41/decode3/en2/tl.*'),key=os.path.getmtime)[-1]
rows=[x.split() for x in open(f)]; lo=min(int(x[1],16) for x in rows); base=0 if lo in txt else lo-min(txt); g={}
for x in rows: g.setdefault(int(x[0]),[]).append((int(x[1],16)-base,int(x[2])/1725,int(x[3])/1725))
e=sorted(g,key=lambda q:max(z[2] for z in g[q]))
for q in (e[-1],):
    print(' group',q,'end %.2f'%max(z[2] for z in g[q])); out=[]
    for a,s,t in g[q]:
        i=txt.get(a,'?')
        if t-s>.05 or 'barrier' in i: out.append('%.2f-%.2f %s @%x'%(s,t,i[:60],a))
    print('   '+'\n   '.join(out[:60]))
os.unlink(f)
