"""dry.py [IQ]: dry runs of dec2b (ed3ee580) for the memory plan of 188 slots + p8 per mode. No card."""
import re,sys
s=open('/srv/dev/projects/ds41-iq1m/clrace3/work/audit_dec2/dry.py').read(); g={}; exec(s[:s.index('C=[]')],g)
import subprocess,os
def run(mode,name,**ch):
    e={k:v for k,v in os.environ.items() if not k.startswith('VJ_')}; e.update(g['E'] if mode=='spec' else g['EC']); e.pop('VJ_SPEC_OPT_M1',None); e.pop('VJ_SPEC_OPT_M6',None); e['VJ_SPEC_DRY']='1'
    for k,v in ch.items():
        if v is None: e.pop(k,None)
        else: e[k]=v
    f=g['P']+('/accept/work/prompts_c2_staging.txt' if mode=='spec' else '/clctx/work/chat/messages.txt')
    iq=sys.argv[1] if len(sys.argv)>1 else g['D']+'/iq'
    r=subprocess.run(['nice','taskset','-c','0-8,12-20',iq,'--no-fallback','--'+mode,g['M'],g['P']+'/dsdense/work/qual6/place/S315_draft240GiB.place',g['D']+'/mod',f,'192' if mode=='spec' else '200'],env=e,capture_output=True,text=True,errors='replace')
    t=r.stdout+r.stderr; k=re.search(r'cache_slots=(\d+)',t); a=re.search(r' arena=(\d+)',t); ar=re.search(r'auto slots: (\d+)',t); tb=re.search(r'DERIVED tile buffers.*',t); sp=re.search(r'left under the card limit after it=(-?\d+)',t); ref=re.search(r'refused.*',t)
    print(f'{mode} {name:46s} rc={r.returncode} slots={k and k[1]} auto={ar and ar[1]} block={a and a[1]} left_after_split={sp and sp[1]} {tb[0][8:] if tb else ""} {ref[0][:150] if ref else ""}',flush=True); return r.returncode,t
if __name__=='__main__':
    S=dict(VJ_IQ_CACHE_SLOTS='auto'); Z=dict(VJ_IQ_CACHE_SPLIT='64:2498560')
    run('spec','today'); run('spec','auto',**S); run('spec','auto split',**S,**Z); run('spec','auto split p8=1',**S,**Z,VJ_IQ_DENSE_P8='1'); run('spec','188 as a number, split',VJ_IQ_CACHE_SLOTS='188',**Z)
    run('spec','no card limit named',VJ_IQ_CARD_LIMIT_GIB=None); run('spec','auto split, no card limit named',VJ_IQ_CARD_LIMIT_GIB=None,**S,**Z)
    run('spec','no draft, auto split',**S,**Z,VJ_SPEC_DRAFT='none',VJ_SPEC_DRAFT_BYTES=None); run('spec','no draft, 36',VJ_SPEC_DRAFT='none',VJ_SPEC_DRAFT_BYTES=None)
    run('chat','today'); run('chat','p8=1',VJ_IQ_DENSE_P8='1')
    for n in (56,57): run('chat',f'{n} full',VJ_IQ_CACHE_SLOTS=str(n))
    for f in (36,):
        lo,hi=f+1,200
        while lo<hi:
            m=(lo+hi+1)//2
            e=dict(VJ_IQ_CACHE_SLOTS=str(m),VJ_IQ_CACHE_SPLIT=f'{f}:2498560')
            import io,contextlib
            with contextlib.redirect_stdout(io.StringIO()): rc,_=run('chat','x',**e)
            if rc==0: lo=m
            else: hi=m-1
        run('chat',f'most with {f} full + small',VJ_IQ_CACHE_SLOTS=str(lo),VJ_IQ_CACHE_SPLIT=f'{f}:2498560')
