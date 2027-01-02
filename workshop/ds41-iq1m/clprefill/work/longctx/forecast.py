# forecast.py: drafted writing at 256K and 1M from MEASURED parts. Step walls and step mix: prose1.log (12,480 and 12,864 words). Longer passes: medians of rows3a (1M), rows3c (256K) against 1,200 in the same run, with longchain and the splits.
# Expert switches: whole1. Assumed: the mix of the short place, savings of p8 and the expert switches do not depend on the position, RAM waits x slots factor (real_long.log, mean of the four long texts).
import re,collections
L='/srv/dev/projects/ds41-iq1m/clprefill/work/cards/prose1.log'
S=collections.defaultdict(list); seen=set()
for l in open(L):
    m=re.match(r'SPEC STEP (\S+) (\S+) s=(\d+) rows=(\d) keep=(\d) wall=([\d.]+)ms .*ram_wait=(\d+)us',l)
    if m: S[m[1]].append((int(m[4]),int(m[5]),float(m[6]),int(m[7])/1e3,m[2]))
B12={1:11.541,2:19.192,3:22.485,4:26.987,5:31.519,6:31.427}; N12={1:11.541,2:18.353,3:21.368,4:25.773,5:29.793,6:31.427}
C12={1:11.507,2:19.121,3:24.365,4:28.088,5:35.258,6:32.970}; D12={1:11.507,2:18.355,3:22.936,4:25.844,5:33.018,6:32.970}
F={'256K':(C12,D12,{1:13.568,2:21.856,3:27.362,4:31.079,5:36.429,6:36.464},{1:13.568,2:20.462,3:25.952,4:28.944,5:32.774,6:34.499},(.90+.78+1.16+1.70)/(.83+.70+1.03+1.53),.296),
   '1M':(B12,N12,{1:13.535,2:22.385,3:27.473,4:32.779,5:38.305,6:38.331},{1:13.535,2:21.040,3:25.468,4:30.101,5:34.691,6:36.731},(2.49+1.45+3.41+3.88)/(.83+.70+1.03+1.53),1.299)}
E={1:-.118,2:.806,3:.816,4:.998,5:1.334,6:1.026}
for a in S: s=S[a]; print('MEASURED prose1',a,'steps',len(s),'words',sum(x[1] for x in s),'tok/s %.1f'%(1e3*sum(x[1] for x in s)/sum(x[2] for x in s)),'words/step %.2f'%(sum(x[1] for x in s)/len(s)),'ram wait %.2f ms/step'%(sum(x[3] for x in s)/len(s)))
for k,(b0,n0,b,n,ram,copy) in F.items():
    print(k,'RAM factor %.2f, history copies %.2f ms per step'%(ram,copy))
    for a in S:
        new=a.endswith('new'); z,f=(n0,n) if new else (b0,b); t=w=0
        for r,kp,wall,rw,_ in S[a]: t+=wall+(f[r]-z[r])+(ram-1)*rw-(E[r] if new else 0); w+=kp
        c=t+copy*len(S[a]); print('  FORECAST %-24s %.1f tok/s (%.2f ms/word), with the tool copying the history %.1f'%(a,1e3*w/t,t/w,1e3*w/c))
