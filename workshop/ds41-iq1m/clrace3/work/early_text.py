"""early_text.py: early fetch per TEXT, one row, against the RAM experts that text needs. SIMULATED with sim() of early_sim3.py, 236 slots; added work 270 us per step at most (DERIVED, proof).
No routes of p12k or m12k are recorded, so this gives the relation gain <-> RAM experts, not a run on those texts. The 12 texts are short: 16 words warm-up, 48 counted."""
import numpy as np
s=open('early_sim3.py').read(); exec(s[:s.index("print('as rebuilt")]); allseg=list(seg); alltxt=txt.copy(); R=[]
for t in range(len(allseg)):
    seg=[allseg[t]]; txt=np.where(alltxt==t,0,-1)
    for rows,a,f in((1,120,160),(2,190,290)):
        z=sim(rows,0,a,f,218.,0.,ordin=236,roll=0); v=sim(rows,6,a,f,218.,80.,ordin=236,roll=0); R.append((rows,z[1],z[0],z[0]-v[0],v[2],v[3])); print(allseg[t][0] if not isinstance(allseg[t],str) else allseg[t],'rows',rows,'RAM experts %.2f wait %.0f saved %.0f early right %.2f wrong %.2f'%(z[1],z[0],z[0]-v[0],v[2],v[3]),flush=True)
for rows in(1,2):
    x=np.array([r[1:] for r in R if r[0]==rows]); k=(x[:,0]*x[:,2]).sum()/(x[:,0]**2).sum(); print(f'rows {rows}: saved per RAM expert {k:.0f} us (texts {np.min(x[:,2]/x[:,0]):.0f} to {np.max(x[:,2]/x[:,0]):.0f}); 270 us of added work are paid from {270/k:.2f} RAM experts per step')
