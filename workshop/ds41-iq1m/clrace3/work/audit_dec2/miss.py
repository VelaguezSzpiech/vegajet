import os,re
T='/srv/dev-bulk/builds/ds41-iq1m-clctx'; D=T+'/dec2b'; A='/srv/dev-bulk/builds/ds41-iq1m-clrace3/audit_dec2'
s=open('/srv/dev/projects/ds41-iq1m/clrace3/work/audit_dec2/dry.py').read(); g={}
exec(s[:s.index('C=[]')].replace("D+'/iq'",'IQ').replace("D+'/mod'",'MODS'),g); g['IQ']=D+'/iq'; g['MODS']=A+'/miss'
print(len(os.listdir(D+'/mod')),len(os.listdir(A+'/miss')),[f for f in os.listdir(D+'/mod') if 'gu_deal' in f])
for k in ('spec','chat'):
    for n,e in (('default',{}),('staging both',{'VJ_SPEC_OPT_M1':'staging','VJ_SPEC_OPT_M6':'staging'})): print(g['run']((k,'gu_deal missing, '+n,e)))
