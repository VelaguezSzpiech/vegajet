"""credit.py : what the gate's own calculation leaves of the bundle with prose numbers. Read only, no queue, no entry."""
import sys,json; R='/srv/dev/projects/ds41-iq1m'; sys.path[:0]=[R+'/gate',R+'/gate/math_engine']
from pathlib import Path
from engine import lessons
for name,f in(('as committed',920),('prose, per step, simulated',406),('prose, per step, guesses corrected for the drawing',340),('prose, only passes with 2 to 6 rows',817),('prose, low end at 45 us per RAM expert',62)):
    p=json.load(open(R+'/clrace3/src/proofs/draft-bundle-early-fetch/proof.json')); p['_dir']=R+'/clrace3/src/proofs/draft-bundle-early-fetch'; p['impact']['parts'][0]['delta_us']=f/40; p['impact']['step_us_saved']=f+543.
    try: us,why=lessons.credit(p,slug='draft-bundle-early-fetch',root=Path(R)); print(f'{name}: fetch {f} + word choice 543 booked; the gate leaves {us:.0f}; ',' / '.join(why)[:420])
    except Exception as x: print(name,type(x).__name__,x)
