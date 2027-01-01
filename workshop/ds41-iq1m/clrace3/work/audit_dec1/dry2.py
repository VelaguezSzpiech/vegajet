import re
s=open('/srv/dev/projects/ds41-iq1m/clrace3/work/audit_dec1/dry.py').read(); i=s.index('C=[('); exec(s[:i])
X={'VJ_IQ_CACHE_SLOTS':'auto','VJ_IQ_CACHE_SPLIT':'64:2498560'}
C=[('chat','auto',{'VJ_IQ_CACHE_SLOTS':'auto'}),('chat','auto two sizes',X),('chat','fixed 132',{'VJ_IQ_CACHE_SLOTS':'132'}),('chat','fixed 188 two sizes',{**X,'VJ_IQ_CACHE_SLOTS':'188'}),('chat','fixed 60',{'VJ_IQ_CACHE_SLOTS':'60'}),('chat','auto p8=1',{'VJ_IQ_CACHE_SLOTS':'auto','VJ_IQ_DENSE_P8':'1'}),('spec','fixed 132',{'VJ_IQ_CACHE_SLOTS':'132'})]
print({k:v for k,v in EC.items() if 'DRAFT_BYTES' in k or 'LIMIT' in k or 'SLOTS' in k})
with cf.ThreadPoolExecutor(4) as x:
    for r in x.map(run,C): print(r,flush=True)
