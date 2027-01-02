"""Mutants of the prompt default: a changed copy of one header each, the default test must fail on every one."""
import os,subprocess,concurrent.futures as cf
T='/srv/dev-bulk/builds/ds41-iq1m-clprefill/'; S=T+'merge/core/'; M='ds41_iq1m_prompt_math.hpp'; L='ds41_iq1m_tile.hpp'
P='constexpr Masks precise{0xfe,1};'; E='exact=0x380fa'; Q=[]
def m(n,f,a,b): Q.append((n,f,a,b))
m('dot16-0',M,P,'constexpr Masks precise{0xfe,0};'); m('dot8-ff-dot16-0',M,P,'constexpr Masks precise{0xff,0};'); m('dot8-ff',M,P,'constexpr Masks precise{0xff,1};'); m('dot16-3',M,P,'constexpr Masks precise{0xfe,3};')
for i in range(1,8): m(f'dot8-without-{1<<i:x}',M,P,f'constexpr Masks precise{{0x{0xfe&~(1<<i):x},1}};')
for i in range(18):
    if 0x380fa>>i&1: m(f'exact-without-{1<<i:x}',M,E,f'exact=0x{0x380fa&~(1<<i):x}')
for x in (1,4,0x100,0x800,0x1000,0x2000): m(f'exact-with-{x:x}',M,E,f'exact=0x{0x380fa|x:x}')
m('limit-4095',M,'limit=4096','limit=4095'); m('limit-4097',M,'limit=4096','limit=4097'); m('shortcut-368',M,'shortcut=384','shortcut=368'); m('shortcut-400',M,'shortcut=384','shortcut=400'); m('exact-above-limit',M,'total>limit) return true;','total>limit) { if (total>limit) p.set=0x38000; return true; }')
# the switches are right, the launch is not
m('o_a-one-plane',L,'return dot16&d8_q5k&z?2:dot8&z?1:0;','return dot16&d8_q5k&z?1:dot8&z?1:0;'); m('o_b-float',L,'return dot16&d8_q5k&z?2:dot8&z?1:0;','if (!std::strcmp(name,"q5k_2048_cut")) return 0; return dot16&d8_q5k&z?2:dot8&z?1:0;')
m('wrong-group-step',L,'a.x=to; a.gx=uint32_t(TileLayout::packed(t,nc,pl)/4);','a.x=to; a.gx=uint32_t(TileLayout::packed(t,nc,1)/4);'); m('dot16-not-applied',L,'card.dot16=p.math.dot16;','card.dot16=0;'); m('threads-1',L,'use(p.set); pipe=true; host_threads=4;','use(p.set); pipe=true; host_threads=1;')
def go(q):
    n,f,a,b=q; s=open(S+f).read(); assert s.count(a)==1,(n,s.count(a)); d=T+'mut/'+n+'/inc/core'; os.makedirs(d,exist_ok=True); open(d+'/'+f,'w').write(s.replace(a,b))
    r=subprocess.run([T+'deft.sh',n,T+'mut/'+n+'/inc'],capture_output=True,text=True); return n,r.returncode,r.stdout.strip()
bad=0
with cf.ThreadPoolExecutor(3) as x:
    for n,rc,o in x.map(go,Q):
        ok=rc==1 and 'FAIL' in o; bad+=not ok; print('caught ' if ok else 'MISSED ',o[:300],flush=True)
print(f'{len(Q)-bad} of {len(Q)} mutants caught',flush=True)
