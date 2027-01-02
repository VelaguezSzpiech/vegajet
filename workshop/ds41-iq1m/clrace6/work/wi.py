import sys,collections,statistics as st
F,R,ARM=sys.argv[1],int(sys.argv[2]),sys.argv[3]
src=open('/srv/dev/projects/ds41-iq1m/clattn/work/dagbase.py').read()
sys.argv=['d',F,str(R),ARM]; exec(src)
B=[build(x) for x in res]; allq=lambda q,i:True
def run(f):
    o=[]
    for N,dep,pure,role,Q,T,first,ht,by in B:
        # first post of a layer vs second
        o.append(span(N,dep,{k:max(.0,f(k,v,role)) for k,v in pure.items()},Q,first,allq)[0]+ht)
    return st.mean(o)
base=run(lambda k,v,r:v)
s=lambda k,p:k.n.startswith(p)
pre=lambda k,v,r:0. if s(k,('state_prepare','prepare')) else v+2.5 if s(k,'mixpair_qa') else v+.7 if r.get(k)=='q_b' else v
prel=lambda k,v,r:0. if s(k,('state_prepare','prepare')) else v+4 if s(k,'mixpair_qa') else v
def mk(*fs):
    def g(k,v,r):
        for f in fs: v=f(k,v,r)
        return v
    return g
mixq=lambda k,v,r:v-4 if s(k,'mixpair_qa') else v
post3=lambda k,v,r:v-3 if s(k,'post_y') else v
yc=lambda k,v,r:0. if k.r>0 and k.part=='chain' and s(k,'kfd_memcpy') and r.get(k)=='wait' else v
pub=lambda k,v,r:0. if s(k,'p2p_pub') and k.r>0 else v+.5 if r.get(k)=='o_a o_b post' and k.r>0 else v
bm=lambda k,v,r:12. if s(k,'bf16_multi') else v
half=lambda k,v,r:3.1+(v-3.1)*.5 if s(k,('wave_score','idx_select')) else v
gu=lambda k,v,r:v-5 if s(k,'mixpair_gu') else v
C={'prep split into qa push + q_b':pre,'prep by last group of qa (+4)':prel,'mix away from qa (-4)':mixq,'post -3':post3,'y copy gone':yc,'p2p_pub gone':pub,'bf16_multi 12':bm,'index half':half,'mixpair_gu -5':gu,
 'pre+mix+post':mk(pre,mixq,post3),'pre+mix+post+yc+pub':mk(pre,mixq,post3,yc,pub),'all+bm+half':mk(pre,mixq,post3,yc,pub,bm,half),'all+gu':mk(pre,mixq,post3,yc,pub,bm,half,gu)}
print('base',round(base))
for n,f in C.items(): print(f'{run(f)-base:+7.0f} {n}')
# rawpost with the simulated differences of c2.log (post -2.24, qa+tail +1.65, gate/up +2.98; pull_y against wait: +1 and +2.3 assumed)
pr0=lambda k,v,r:0. if s(k,('state_prepare','prepare')) else v+1.65 if s(k,'mixpair_qa') else v+2.98 if s(k,'mixpair_gu') else v-2.24 if s(k,'post_y') else v
def pw(d): return lambda k,v,r:v+d if s(k,'p2p_wait') and k.r>0 and r.get(k)=='wait' else v
for n,f in {'rawpost, card 0 only':pr0,'rawpost + pull (+1.0)':mk(pr0,yc,pw(1.)),'rawpost + pull (+2.3)':mk(pr0,yc,pw(2.3)),'pull only':mk(yc,pw(1.)),
  'rawpost, qa_raw as slow as c2 first order (+5.1)':mk(pr0,yc,pw(1.),lambda k,v,r:v+3.47 if s(k,'mixpair_qa') else v)}.items(): print(f'{run(f)-base:+7.0f} {n}')
# selector layers: products on card 1 while card 0 runs QA (card 0 then only waits for a flag, about 1.5 us + queue 3.1 = w)
def sel(w,names): return lambda k,v,r: (w if s(k,'bf16_multi') else 0.) if k.r==0 and s(k,names) else v
RP=mk(pr0,yc,pw(1.))
b2=run(RP)
for n,f in {'multi -> flag 4.6':sel(4.6,('bf16_multi',)),'multi+compress -> 4.6':sel(4.6,('bf16_multi','compress')),'multi+compress+ikey -> 4.6':sel(4.6,('bf16_multi','compress','ikey')),
  'same, 10 us late':sel(10.,('bf16_multi','compress','ikey'))}.items(): print(f'{run(mk(RP,f))-b2:+7.0f} on top of rawpost: {n}')
print({k.n for k in B[0][2] if k.r==0 and k.part=='chain'})
