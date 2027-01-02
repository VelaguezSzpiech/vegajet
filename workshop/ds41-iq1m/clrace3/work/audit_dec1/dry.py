"""dry.py: dec1b/iq --spec and --chat up to the cards (VJ_SPEC_DRY=1), one setting changed per case. Prints rc and the line that names switches or the refusal."""
import subprocess,os,re,concurrent.futures as cf
P='/srv/dev/projects/ds41-iq1m'; D='/srv/dev-bulk/builds/ds41-iq1m-clctx/dec1b'; W=P+'/clrace3/work'
M='/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf'
E=dict(x.split('=',1) for x in f'''VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_SPEC_DRAFT=dspark VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1 VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_ARMS=41,41
VJ_SPEC_PROMPTS=prose1 VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH={P}/cldraft/src/tests/data/engram_hash_tables.bin VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS={P}/dshead/work/tables VJ_SPEC_BODY_MODS={W}/mods/body_v9 VJ_SPEC_HEAD_MODS={W}/mods/head_v12'''.split())
s=open(P+'/clctx/work/chat/chat.sh').read(); body=s[s.index('cmd=('):s.index('env -u VJ_ALLOW_GPU')]
sub=lambda v:v.strip('"').replace('${END:-285}','285').replace('$P',P).replace('$W',W).replace('$D',D)
EC={k:sub(v) for k,v in dict(re.findall(r'\b(VJ_\w+)=("[^"]*"|\S+)',body)).items() if k not in ('VJ_IQ_DENSE_P8','VJ_CHAT_LAYOUT')}
A,B='VJ_SPEC_OPT_M1','VJ_SPEC_OPT_M6'; N,Q='VJ_SPEC_NEW_M1','VJ_SPEC_NEW_M6'
def run(c):
    mode,name,ch=c; e={k:v for k,v in os.environ.items() if not k.startswith('VJ_')}; e.update(E if mode=='spec' else EC); e['VJ_SPEC_DRY']='1'
    for k,v in ch.items():
        if v is None: e.pop(k,None)
        else: e[k]=v
    f=P+('/accept/work/prompts_c2_staging.txt' if mode=='spec' else '/clctx/work/chat/messages.txt')
    r=subprocess.run(['nice','taskset','-c','0-8,12-20',D+'/iq','--no-fallback','--'+mode,M,P+'/dsdense/work/qual6/place/S315_draft240GiB.place',D+'/mod',f,'192' if mode=='spec' else '200'],env=e,capture_output=True,text=True,errors='replace')
    t=(r.stdout+r.stderr).strip().split('\n'); m=[x for x in t if re.search(r'refus|bad |SPEC (ARMS|MASK|DIAG)|switches|one row|cache_slots|reserve|auto slots|beside',x)]; return f'{mode} {name:38s} rc={r.returncode}\n'+'\n'.join('      '+x[:700] for x in m[:9])
C=[('spec','as given, no OPT',{}),('spec','no switch at all',{'VJ_FLOW_OPT':None}),('spec','FLOW_OPT misspelled',{'VJ_FLOW_OPT':'rawsell'}),
('spec','ship',{A:'ship-row1',B:'ship-rows'}),('spec','M1 only',{A:'ship-row1'}),('spec','M6 only',{B:'ship-rows'}),('spec','M1 misspelled',{A:'ship-row',B:'ship-rows'}),('spec','M6 misspelled',{A:'ship-row1',B:'ship-row6'}),('spec','swapped',{A:'ship-rows',B:'ship-row1'}),
('spec','unknown bit 40 set',{A:'0x12000df597ffa',B:'0x20005f5b5ffa'}),('spec','unknown bit 55',{A:hex(0x2000df597ffa|1<<55),B:'0x20005f5b5ffa'}),('spec','old VJ_IQ_DENSE_R64=1',{'VJ_IQ_DENSE_R64':'1'}),
('spec','NEW_M1 misspelled arm 141',{A:'ship-row1',B:'ship-rows','VJ_SPEC_ARMS':'41,141','VJ_IQ_DENSE_P8':'3',N:'dense8'}),('spec','NEW_M6 misspelled arm 141',{A:'ship-row1',B:'ship-rows','VJ_SPEC_ARMS':'41,141','VJ_IQ_DENSE_P8':'3',Q:'gudeal+x'}),
('spec','slots 36',{'VJ_IQ_CACHE_SLOTS':'36'}),('spec','slots 188 one size',{'VJ_IQ_CACHE_SLOTS':'188'}),('spec','auto',{'VJ_IQ_CACHE_SLOTS':'auto'}),('spec','auto with two sizes',{'VJ_IQ_CACHE_SLOTS':'auto','VJ_IQ_CACHE_SPLIT':'64:2498560'}),('spec','auto without draft bytes',{'VJ_IQ_CACHE_SLOTS':'auto','VJ_SPEC_DRAFT_BYTES':None}),('spec','split bad',{'VJ_IQ_CACHE_SPLIT':'64'}),
('chat','as chat.sh',{}),('chat','auto slots',{'VJ_IQ_CACHE_SLOTS':'auto'}),('chat','M1 only',{A:'ship-row1',B:None}),('chat','M6 misspelled',{B:'ship-rowz'}),('chat','none',{'VJ_FLOW_OPT':None,A:None,B:None})]
with cf.ThreadPoolExecutor(5) as x:
    for r in x.map(run,C): print(r,flush=True)
