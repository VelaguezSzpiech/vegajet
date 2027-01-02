"""slots1m_run.py: forecast for the slot run (slots1m.sh): p12k at 1,047,744 with 36 and 64 slots, every pass from an EMPTY cache, 192 words read behind the state (six rows at a time), then 191 words.
SIMULATED counts x MEASURED cost per RAM expert (low, high as in slots1m_steps.py). Step sequence = both new passes of prose2 at 12,480. Rejected rows take the experts of the real word."""
import slots1m as S,slots1m_steps as Z,numpy as np
v=S.T['p12k'][0]; at=S.T['p12k'][1]-192; w=v[at:at+192+191]; B=S.BIG
for name,plain in(('draft',False),('plain',True)):
    r={n:Z.run(Z.refs(w,192,plain),[(B,n)]) for n in(36,48,64,100)}; a=r[36]
    print(name,' | '.join(f'{n} slots {x[0]:.2f} experts/step, wait {x[1]:.2f}..{x[2]:.2f} ms, gain {a[1]-x[1]:.2f}..{a[2]-x[2]:.2f}' for n,x in r.items()))
