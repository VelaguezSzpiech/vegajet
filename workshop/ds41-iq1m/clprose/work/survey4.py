"""Summary of the forced-code run: errors against the followed step, codes taken over, distances."""
import re,sys,numpy as np
L=[l for l in open(sys.argv[1],errors='replace')]
C=[l for l in L if l.startswith('CONTROL ') and 'follows=SPOILED' not in l]
for k in ('six','one'):
    r=np.array([float(re.search(r'relL2=(\S+)',l)[1]) for l in C if f'follows={k}' in l]); m=np.array([float(re.search(r'layer=(\S+)',l)[1]) for l in C if f'follows={k}' in l]); f=np.array([int(re.search(r'taken over=(\d+)',l)[1])+int(re.search(r'compressed=(\d+)',l)[1]) for l in C if f'follows={k}' in l])
    if len(r): print('follows',k,'places',len(r),'relL2 median %.1e 99%% %.1e max %.1e above 1e-6: %d'%(np.median(r),np.percentile(r,99),r.max(),(r>1e-6).sum()),'| largest router difference of a layer: median %.1e max %.1e'%(np.median(m),m.max()),'| codes taken over',f.sum(),'at',(f>0).sum(),'places')
F=[l for l in L if l.startswith('FLIP') and 'NOT A NEAR' not in l]; d=np.array([float(re.search(r'distance=(\S+)',l)[1]) for l in F]); print('codes near a tie',len(d),'relative distance median %.1e max %.1e'%(np.median(d),d.max()) if len(d) else '')
