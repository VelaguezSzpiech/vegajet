from pathlib import Path
import json
base="stock"
candidate="long"
plan=[]
def line(*a):plan.append(' '.join(map(str,a)))
def variant(role,spec,b=2048,flag=None):
    if flag is None:flag=0 if spec==base else 2
    line("variant",role,spec,b,flag)
for stop in (8192,249984,1047552):
    line('load',stop)
    c=2 if stop==1047552 else 4
    line('suite','original')
    if stop!=249984:
        for i,k in enumerate(('prose','code','edit')):
            variant("raw",base)
            line("decode",k,1,0,256,0)
            order=(base,candidate) if (i%2==0)==(stop==8192) else (candidate,base)
            for role,names in [('noise0',[base]),('trial',order),('confirm',order[::-1]),('noise1',[base])]:
                for spec in names:
                    variant(role,spec)
                    line('decode',k,1,2,256,0)
    for m in (1,2,3,4,6,8,12,16,20,24):
        for spec in ((base,candidate) if m%3 else (candidate,base)):
            variant("fixed",spec)
            line("verify","fixed",1,m,24,0)
            if spec==candidate:line("tags","fixed",1,m,4,0)
    if stop>8192:
        for spec,b,flag in [('long',2048,2),('wide',16384,2),('prompt',16384,6),('decode',16384,10),('exactprompt',2048,18)]:
            variant("index",spec,b,flag)
            line("recall",f"facts{stop}",c,0,256,0)
            if spec in ('wide','prompt','exactprompt'):
                line("recall",f"facts{stop}",c,2,256,0)
            if stop==249984:line("teacher","ib1"+spec,4,2,160,0)
            if spec=='wide':
                for m in (1,2,4,8,12,16,24):line("verify","fixed",1,m,16,0)
    line("suite","public")
    variant("open",candidate)
    for width in ((1,2,4) if stop==8192 else ((1,4) if stop==249984 else (1,2))):
        for k in ('prose','code','edit'):
            for d in (0,2):line('decode',k,width,d,256,0)
    for k in ('prose','code','edit'):
        line('features','public-'+k,1,7,256,0)
name="idx1"
Path("bench/idx1.plan").write_text('\n'.join(plan)+'\n')
Path("wave-b1/wave.json").write_text(json.dumps(dict(name=name,bank="bench-i",plan="idx1.plan",base=base,
     specs=[candidate],width=1,contexts=[8192,1047552]),indent=2))
print(len(plan),'plan operations')
