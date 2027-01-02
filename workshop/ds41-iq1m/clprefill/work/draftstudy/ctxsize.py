"""Does copying find more in a longer context? Same last 3,000 words of the 12K prose text, only the last C words before them known. A place counts when the draft could take the copy: 6 equal words."""
import numpy as np
x=np.fromfile('/srv/dev/projects/ds41-iq1m/clrace3/work/long/p12k_on.ids','i4').tolist(); s=len(x)-3000
for n in (4,6,8):
    r=[]
    for C in (1000,3000,6000,10800):
        last={}; use=run=0
        for i in range(max(n,s-C),len(x)-5):
            g=tuple(x[i-n:i]); j=last.get(g)
            if i>=s and j is not None:
                use+=1; k=0
                while k<5 and x[j+k]==x[i+k]: k+=1
                run+=k
            last[g]=i
        r.append(f'{C}: {use/2995:.3f} of places, {run/max(1,use):.1f} words')
    print('match',n,'|',' | '.join(r))
