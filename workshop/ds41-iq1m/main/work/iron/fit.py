# Fit the two free costs of a fetch on part of the measurement, check on everything held out.
import json, sys
import numpy as np
d=np.loadtxt('/srv/dev/projects/ds41-iq1m/main/work/iron/calib.csv',delimiter=',')
bw=np.array([14.06,7.16,14.07]); lb=(d[:,5:8]/bw/1e3).max(1); k=d[:,2]; layer=d[:,1]; t=d[:,8]
fit=(layer%2==0)&np.isin(k,[1,6]); A=np.c_[np.ones(fit.sum()),k[fit]]
(c,o),*_=np.linalg.lstsq(A,t[fit]-lb[fit],rcond=None)
pred=lb+c+o*k; rows=[]; test=(layer%2==1)&(k<=6)
for q in (1,2,3,4,5,6,8,12):
    m=(layer%2==1)&(k==q); rows.append(dict(experts=q,n=int(m.sum()),measured_us=round(float(t[m].mean()),1),forecast_us=round(float(pred[m].mean()),1),error=round(float(pred[m].mean()/t[m].mean()-1),4)))
per=[]
for l in range(1,40,2):
    m=(layer==l)&(k<=6); per.append(float(pred[m].mean()/t[m].mean()-1))
one=np.abs(pred[test]/t[test]-1)
out=dict(fixed_us=round(float(c),2),per_expert_us=round(float(o),2),fit='even layers, 1 and 6 experts, %d fetches'%fit.sum(),held_out='odd layers, %d fetches up to 6 experts'%test.sum(),by_experts=rows,worst_layer_error=round(max(map(abs,per)),4),single_fetch_median_error=round(float(np.median(one)),4),single_fetch_p90_error=round(float(np.quantile(one,.9)),4))
json.dump(out,open('/srv/dev/projects/ds41-iq1m/main/work/iron/fit.json','w'),indent=1); print(json.dumps(out,indent=1))
