import sys,re; iq='/srv/dev-bulk/builds/ds41-iq1m-clrace3/stack1r/iq'; old='/srv/dev-bulk/builds/ds41-iq1m-clctx/dec3b/iq'
sys.argv=['x',iq]; exec(open('/srv/dev/projects/ds41-iq1m/clrace3/work/stack/dry.py').read().split("if __name__")[0])
N=dict(VJ_IQ_CACHE_SLOTS=None,VJ_IQ_CACHE_SPLIT=None,VJ_IQ_DENSE_P8=None)
def clean(t): return sorted(set(re.sub(r'\d+\.\d+ ?(s|ms|MiB)','T',l) for l in t.split('\n') if re.match('DERIVED|SPEC|refused|MODULE',l)))
def two(mode,name,**ch):
    sys.argv[1]=iq; a=run(mode,'new '+name,**{**N,**ch}); sys.argv[1]=old; b=run(mode,'staging '+name,**{**N,**{k:v for k,v in ch.items() if k!='VJ_SPEC_STACK'}}); x,y=clean(a[1]),clean(b[1]); print('   only new:',[l[:200] for l in x if l not in y],'only staging:',[l[:200] for l in y if l not in x])
for m,n,c in (('spec','nothing named',{}),('spec','off',dict(VJ_SPEC_STACK='off')),('spec','off, 64 + p8 named',dict(VJ_SPEC_STACK='off',VJ_IQ_CACHE_SLOTS='64',VJ_IQ_DENSE_P8='1')),('spec','no draft model, 100 slots named',dict(VJ_SPEC_DRAFT='none',VJ_SPEC_DRAFT_BYTES=None,VJ_IQ_CACHE_SLOTS='100')),('chat','nothing named',{}),('chat','p8 named',dict(VJ_IQ_DENSE_P8='1'))): two(m,n,**c)
