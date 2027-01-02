"""CPU reference WITH our quantisation and input roundings (score_q.py k3) at every recorded place; draft words teacher-forced (equal to free drafting up to the first miss). Saves the words."""
import sys,runpy,time,numpy as np,torch; from pathlib import Path
R='/srv/dev/projects/ds41-iq1m/'; names=sys.argv[1:]; sys.argv=['score_q.py','k3']; runpy.run_path(R+'draft/score_q.py',run_name='__main__'); sys.argv=['score.py','dspark']; g=runpy.run_path(R+'draft/score.py',run_name='lib')
for t in names:
    o=Path(f'k3_{t}.npy'); t0=time.time()
    if o.exists(): continue
    n,p,d=g['cap'](R+f'iq1s/work/caps/{t}.cap'); a=torch.arange(p,n-5); w=g['dspark'](n,p,d,a); np.save(o,w.numpy()); ok=(w==d['ids'][a[:,None]+torch.arange(1,6)]).long().cumprod(1).sum(1).float(); print(t,len(a),f'{ok.mean():.3f}',f'{time.time()-t0:.0f} s',flush=True)
