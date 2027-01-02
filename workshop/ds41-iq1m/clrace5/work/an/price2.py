import re
s=open('/srv/dev/projects/ds41-iq1m/clrace5/work/an/price.py').read()
s=s.replace("o={}\n","""
sd=lambda k:k.part=='chain' and k.n=='dense_q5k_row1'
dn=lambda k:rt(k) and k.n.startswith('down_')
sg=lambda k:k.part=='chain' and k.n in('dense_q5k_gu_row1','mixpair_gu')
base=comb(*n)
for g in (0.9,1.6,2.6):
    T[f'all + shared gu+Down {g}']=lambda k,v,g=g:base(k,v)-(g if sg(k) else 0)
    T[f'all + shared Down+routed gu {g}']=lambda k,v,g=g:base(k,v)-(g if gu(k) else 0)
    T[f'all + the three pairs of the half {g}']=lambda k,v,g=g:base(k,v)-(g if gu(k) or dn(k) or sg(k) else 0)
T['all + routed gu 10 % shorter']=lambda k,v:base(k,v)*(.9 if gu(k) else 1)
T['all + routed Down 10 % shorter']=lambda k,v:base(k,v)*(.9 if dn(k) else 1)
T['all + shared gu 10 % shorter']=lambda k,v:base(k,v)*(.9 if sg(k) else 1)
o={}
""",1)
exec(s)
