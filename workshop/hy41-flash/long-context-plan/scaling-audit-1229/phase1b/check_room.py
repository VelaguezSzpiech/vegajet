from pathlib import Path
import os, re, subprocess as sp
base=Path(__file__).absolute().parent
pack=base.parents[1]/'cert-1229-1229/slots/serve/full/fast/passive-1/A4/build/engines/hy41'
exe=base/'cpu/room'
assert not re.search(r'kfd::Device::(?!PackItem)|unused_main|kfd_ioctl',sp.check_output(['nm','-C',exe],text=True))
assets=[l.split(maxsplit=1)[1] for l in (pack/'models.size').read_text().splitlines()]
code=','.join(str(pack/(k+'.txt')) for k in ('one-base','k-attn','k-en3','k-walk','k-en3-rt','k-exp','k-one'))
env=dict(HY41_TRACE_COMMITTED='2',HY41_RESET_FAR_PADDING='1',VJ_HY41_FAR_QUERY='1',VJ_HY41_LOAD='fast')
def run(width=4,ctx=262144,cache='q8',checked=True,extra=None):
    a,b=os.pipe()
    c,d=os.pipe()
    try:
        args=[exe,'--slot-width',str(width),'--model',assets[0],'--table',assets[1],'--table-copy',assets[2],'--mod',pack/'mod','--prompt-mod',pack/'pmod','--prompt-way','31','--prompt-rows','128','--context',str(ctx),'--cache',cache,'--router-bf16','--code-list',code,'--draft',assets[3],'--draft-q8',assets[4],'--spec-conf','0.80','--arm',(pack/'arm.txt').read_text().strip(),'--serve',f'{a}:{d}']
        if checked: args.append('--check-bounds')
        return sp.run(args,pass_fds=(a,d),capture_output=True,text=True,env={**env,**(extra or {})},timeout=20)
    finally:
        for fd in (a,b,c,d):os.close(fd)
r=run(4,247552,'q5')
print(r.stdout,r.stderr)
assert r.returncode==0 and 'slots=4 replicated=1 draft_loaded=0 speculation=0' in r.stdout
for args in ((2,247552,'q5'),(4,247680,'q5'),(4,247552,'q8'),(4,247552,'q5',False)):
 assert run(*args).returncode
print('PASS CPU metadata only, pinned 4x247552 Q5, four invalid modes rejected')
