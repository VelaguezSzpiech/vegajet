import sys; A=sys.argv[1:]; sys.argv=['sim.py','vj_hy41_prefill_score']+A; exec(open('sim.py').read())
for n,r in (('today',a[0]),('new',b[0])): print(A,n,{k:(round(float(v),3) if isinstance(v,(int,float)) else v) for k,v in r.items() if not hasattr(v,'shape') and len(str(v))<400})
