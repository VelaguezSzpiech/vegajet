"""dry.py: dec2b/iq up to the cards; one setting changed per case. Base = NO VJ_SPEC_OPT_*."""
import re,sys,concurrent.futures as cf
s=open('/srv/dev/projects/ds41-iq1m/clrace3/work/audit_dec1/dry.py').read().replace('ds41-iq1m-clctx/dec1b','ds41-iq1m-clctx/dec2b'); exec(s[:s.index('def run(c)')])
def run(c):
    mode,name,ch=c; e={k:v for k,v in os.environ.items() if not k.startswith('VJ_')}; e.update(E if mode=='spec' else EC); e.pop(A,None); e.pop(B,None); e['VJ_SPEC_DRY']='1'
    for k,v in ch.items():
        if v is None: e.pop(k,None)
        else: e[k]=v
    f=P+('/accept/work/prompts_c2_staging.txt' if mode=='spec' else '/clctx/work/chat/messages.txt')
    r=subprocess.run(['nice','taskset','-c','0-8,12-20',D+'/iq','--no-fallback','--'+mode,M,P+'/dsdense/work/qual6/place/S315_draft240GiB.place',D+'/mod',f,'192' if mode=='spec' else '200'],env=e,capture_output=True,text=True,errors='replace')
    t=(r.stdout+r.stderr).split('\n'); m=[x.split('): ')[0] for x in t if re.search(r'DECODE SW|refus|KERNEL FILES: miss|auto slots',x)]; return f'{mode} {name:34s} rc={r.returncode}\n'+'\n'.join('      '+x[:260] for x in m[:6])
C=[]
for m in ('spec','chat'):
    C+=[(m,'nothing named',{}),(m,'both empty strings',{A:'',B:''}),(m,'M1=staging only',{A:'staging'}),(m,'M6=staging only',{B:'staging'}),(m,'M1=ship-row1, M6 empty',{A:'ship-row1',B:''}),(m,'M1 empty, M6=none',{A:'',B:'none'}),(m,'both staging',{A:'staging',B:'staging'}),(m,'a blank',{A:' '}),
    (m,'FLOW_OPT=none alone',{'VJ_FLOW_OPT':'none'}),(m,'FLOW_OPT not set',{'VJ_FLOW_OPT':None}),(m,'FLOW_OPT=flagpeer alone',{'VJ_FLOW_OPT':'0x20005f5b5ffa'}),(m,'VERIFY_FLOW not set',{'VJ_IQ_VERIFY_FLOW':None}),(m,'VERIFY_FLOW not set, ship named',{'VJ_IQ_VERIFY_FLOW':None,A:'ship-row1',B:'ship-rows'}),(m,'VERIFY_FLOW=0',{'VJ_IQ_VERIFY_FLOW':'0'}),
    (m,'KA_VRAM not set',{'VJ_FLOW_KA_VRAM':None}),(m,'KA_VRAM not set, switches none',{'VJ_FLOW_KA_VRAM':None,A:'none',B:'none'}),(m,'PLANAR=1',{'VJ_IQ_PLANAR':'1'}),(m,'PLANAR_Q1=1',{'VJ_IQ_PLANAR_Q1':'1'}),(m,'EXPERT_ORDER=0',{'VJ_IQ_EXPERT_ORDER':'0'}),(m,'CODE_BOTH not set',{'VJ_CODE_BOTH':None}),(m,'auto slots',{'VJ_IQ_CACHE_SLOTS':'auto'}),(m,'swapped by one default: M1=ship-rows',{A:'ship-rows'}),(m,'M6=ship-row1',{B:'ship-row1'})]
C+=[('spec','arm 141 nothing named',{'VJ_SPEC_ARMS':'41,141','VJ_IQ_DENSE_P8':'3'}),('spec','DRAFT=none',{'VJ_SPEC_DRAFT':'none'}),('spec','DRAFT not set',{'VJ_SPEC_DRAFT':None}),('spec','DRAFT=scripted',{'VJ_SPEC_DRAFT':'scripted'})]
with cf.ThreadPoolExecutor(5) as x:
    for r in x.map(run,C): print(r,flush=True)
