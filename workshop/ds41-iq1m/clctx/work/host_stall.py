# host_stall.py TRACE ROWS ARM: per index layer the gaps without work of at least 8 us, one median step: which launch before, which after, when the next was queued
import sys,importlib.util
sys.argv,a=['x'],sys.argv[1:]
s=importlib.util.spec_from_file_location('il','idle_layer.py');il=importlib.util.module_from_spec(s);s.loader.exec_module(il)
import collections
S={};order=[]
for l in open(a[0]):
    t=l.rstrip('\n').split('\t')
    if t[0]=='M':
        cur=(int(t[1]),int(t[2]))
        if cur not in S: S[cur]=([],{},[]);order.append(cur)
        S[cur][2].append((int(t[4])/1e3,t[3]))
    elif t[0]=='C': S[cur][1][int(t[2])]=tuple(map(int,t[3:7]))
    else: S[cur][0].append(t)
late=collections.Counter();other=collections.Counter();n=0
for c in order:
    if c[1]!=int(a[1]) or c[0]//1000!=int(a[2]): continue
    n+=1;ev=[]
    for t in S[c][0]:
        g0,h0,g1,h1=S[c][1][int(t[2])];off=((h0/1e3-g0/25)+(h1/1e3-g1/25))/2
        if int(t[11]): ev.append((int(t[10])/25+off,int(t[11])/25+off,int(t[2]),t[4].replace('@vram','').replace('vj_ds41_iq1m_',''),int(t[9])/1e3))
    w=[e for e in sorted(ev) if 'p2p_wait' not in e[3]];end=w[0][0]
    for e in w:
        g=e[0]-end
        if g>0: # host's fault as far as the launch was queued after the cards ran dry
            h=min(g,max(0,e[4]-end)) if e[4] else 0
            late['queued late']+=h; other['queued, not started']+=g-h
        end=max(end,e[1])
print(a,'steps',n,{k:round(v/n) for k,v in (late+other).items()})
