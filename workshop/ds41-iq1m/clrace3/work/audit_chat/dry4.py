"""dry.py: iq --chat of chat2 up to the cards (VJ_SPEC_DRY=1), command and environment of chat.sh; one setting or message changed per case."""
import subprocess,os,re,sys
P='/srv/dev/projects/ds41-iq1m'; D='/srv/dev-bulk/builds/ds41-iq1m-clctx/chat4'; W=P+'/clrace3/work'; H=W+'/audit_chat'
s=open(P+'/clctx/work/chat/chat.sh').read(); body=s[s.index('cmd=('):s.index('env -u VJ_ALLOW_GPU')]
env0=dict(re.findall(r'\b(VJ_\w+)=("[^"]*"|\S+)',body)); 
sub=lambda v:v.strip('"').replace('${END:-285}','285').replace('$P',P).replace('$W',W).replace('$D',D)
E={k:sub(v) for k,v in env0.items() if k not in ('VJ_IQ_DENSE_P8','VJ_CHAT_LAYOUT')}
M='/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf'
msgs=open(P+'/clctx/work/chat/messages.txt').read()
extra='\n'.join(['one 1 671','eos 1 1','none 0','m16384 16384 '+' '.join(['5']*16384),'long 20000 '+' '.join(['5']*20000),'badw 3 5 129280 7','tile 1280 '+' '.join(['5']*1280),'short 5 1 2 3'])+'\n'
os.makedirs(H+'/d',exist_ok=True); F=H+'/d/messages.txt'; open(F,'w').write(msgs.rstrip('\n')+'\n'+extra)
def run(name,ch={},words='200',file=F,mods=D+'/mod'):
    e={k:v for k,v in os.environ.items() if not k.startswith('VJ_')}; e.update(E); e['VJ_SPEC_DRY']='1'
    for k,v in ch.items():
        if v is None: e.pop(k,None)
        else: e[k]=v
    r=subprocess.run(['nice','-n19','taskset','-c','0-8,12-20',D+'/iq','--no-fallback','--chat',M,P+'/dsdense/work/qual6/place/S315_draft240GiB.place',mods,file,words],env=e,capture_output=True,text=True,errors='replace')
    t=(r.stdout+r.stderr).strip().split('\n'); m=[x for x in t if re.search(r'refus|bad |VJ_CHAT|error|missing',x)]; print(f'{name:46s} rc={r.returncode} {(m or t)[-1][:190]}',flush=True); return r
if __name__=='__main__' and len(sys.argv)==1:
    run('as chat.sh'); run('p8 matrices',{'VJ_IQ_DENSE_P8':'1'})
    run('p8 = 3',{'VJ_IQ_DENSE_P8':'3'}); run('p8 = 2',{'VJ_IQ_DENSE_P8':'2'}); run('misspelled M6',{'VJ_SPEC_OPT_M6':'ship-rowz'}); run('swapped sets',{'VJ_SPEC_OPT_M1':'ship-rows','VJ_SPEC_OPT_M6':'ship-row1'})
    run('M1 and M6 not set',{'VJ_SPEC_OPT_M1':None,'VJ_SPEC_OPT_M6':None}); run('flow path off',{'VJ_IQ_VERIFY_FLOW':None})
    run('unknown message',{'VJ_CHAT':'a1,zz'}); run('VJ_CHAT_READ=tiles',{'VJ_CHAT_READ':'tiles'}); run('no VJ_CHAT',{'VJ_CHAT':''}); run('word outside the vocabulary',{'VJ_CHAT':'badw'}); run('message with fewer words than told',{'VJ_CHAT':'short'})
    run('draft kernels missing',{'VJ_SPEC_HEAD_MODS':W+'/mods/body_v9'}); run('draft model files missing',{'VJ_SPEC_PACK':'/nonexistent'}); run('Engram files missing',{'VJ_SPEC_ENGRAM':'/nonexistent'})
    run('message of 0 words',{'VJ_CHAT':'a1,none'}); run('first message of 1 word with VJ_CHAT_CHECK=1',{'VJ_CHAT':'one,a1','VJ_CHAT_READ':'tile'}); run('VJ_SPEC_LONG_END=abc',{'VJ_SPEC_LONG_END':'abc'}); run('VJ_IQ_PROMPT8=2',{'VJ_IQ_PROMPT8':'2'})
    run('answer of 7 words',words='7'); run('57 slots',{'VJ_IQ_CACHE_SLOTS':'57'})
if len(sys.argv)>1:
    for v in ('4','01','yes'): run('p8 = '+v,{'VJ_IQ_DENSE_P8':v})
    run('message of 20,000 words',{'VJ_CHAT':'long,a1','VJ_CHAT_READ':'tile'}); run('message ending at 16,384',{'VJ_CHAT':'m16384,one','VJ_CHAT_READ':'tile','VJ_CHAT_CHECK':'0'}); run('one-word message, one-tile message',{'VJ_CHAT':'a1,one,tile','VJ_CHAT_READ':'tile'}); run('folder without gu_deal',mods=sys.argv[1])
