#!/usr/bin/env python3
"""chatslots_read.py S36 AUTO AUTO S36 | test : rules of chat-auto-1m, fixed on 26 Dec before any run. Pairs: logs 1 and 2, logs 4 and 3.
 functions each log passes every rule of clrace3/work/ms1/r1_read.py (state check behind 1M, short chat again as before, lent slots back, lowest free memory at least 64 MiB); a margin that is only OPEN is told
 slots     s36: 36 36 36 usable in card memory; auto: 140 140 140, named by the program (48 full + 92 small), at least nine tenths of them filled on every card behind chat 2
 speed     chat 2 (behind 1,047,552 words), both answers, at the SAME mix of rows (that of both logs together, row numbers present in both): the wait for RAM experts per step at least 1,000 us lower as the mean of both pairs, and
           lower in each pair; the median step time at that mix lower in each pair
 runs      four different logs; each ended with rc=0 in CARD-LOG.tsv. One exception, by name: cs1_s36 ended with rc=90 because the "active" text of the proof of then (ff78e49d) is never printed by the s36 arm; it counts only as an s36
           log and only if that missing text is its single complaint. Added on 26 Dec after cs1_s36 and before any auto load; rules, order and limits above are unchanged.
 Told only: temperatures, tok/s, RAM experts per step, free memory. Not judged: whether the words of two loads are equal (drafts are cut by the clock; equal bits for other slot numbers were MEASURED in slotstwo1m)."""
import os,re,sys,importlib.util
R1='/srv/dev/projects/ds41-iq1m/clrace3/work/ms1/r1_read.py'
def r1():
    s=importlib.util.spec_from_file_location('r1_read',R1); m=importlib.util.module_from_spec(s); sys.dont_write_bytecode=True; s.loader.exec_module(m); return m
def far(t):
    """rows -> [steps, sum experts, sum wait, sum median ms] of the two answers of chat 2"""
    part=re.split(r'^MEASURED CHAT \d+ answer \d+:',t,flags=re.M); out={}; n=0
    for m in re.finditer(r'^MEASURED SPEC chat \S+ prompt=(\d+) .*?median ms by rows=([\d.,-]+)\n(?:(?!^MEASURED SPEC chat ).*\n)*?^MEASURED SPEC counts chat \S+ .*?by rows steps/experts/wait us (.*)$',t,re.M):
        if int(m[1])<=1047552: continue
        n+=1; med=m[2].split(',')
        for r,c,e,w in re.findall(r'(\d):(\d+)/([\d.]+)/(\d+)',m[3]):
            z=out.setdefault(int(r),[0,0,0,0]); c=int(c); z[0]+=c; z[1]+=c*float(e); z[2]+=c*float(w); z[3]+=c*float(med[int(r)-1])
    return out if n==2 else {}
def pair(a,b):
    com=[r for r in a if r in b]; n=sum(a[r][0]+b[r][0] for r in com)
    if not n: return None
    return [sum((a[r][0]+b[r][0])*(a[r][i]/a[r][0]-b[r][i]/b[r][0]) for r in com)/n for i in (1,2,3)]
def judge(ts,rules):
    ok=True; say=[]; add=lambda n,g,x: say.append(f'{"PASS" if g else "FAIL"} {n}: {x}') or bool(g)
    for i,t in enumerate(ts):
        auto=i in (1,2); res=rules(t)[0]; bad=[x[0] for x in res if x[1] is False]; op=[x[0] for x in res if x[1] is None]; ok&=add(f'log {i+1} functions',res and not bad,f'failed {bad}, open {op}')
        u=re.findall(r'^MEASURED SPEC-SLOTS (chat\d)-\S+ chat: usable \d+ per card of (\d+ \d+ \d+) in card memory, filled at the end (\d+) (\d+) (\d+)',t,re.M); want='140 140 140' if auto else '36 36 36'; full=[x for x in u if x[0]=='chat2']
        st=re.findall(r'^SPEC STACK slots per card (\d+): (\d+) of \d+ bytes and (\d+) of',t,re.M); good=len(u)==6 and all(x[1]==want for x in u) and len(full)==2 and all(int(y)*10>=9*int(want.split()[0]) for x in full[-1:] for y in x[2:]) and (st==[('140','48','92')] if auto else not st)
        ok&=add(f'log {i+1} slots',good,f'{sorted(set(x[1] for x in u))} {st} chat 2 filled {[x[2:] for x in full]}')
    p=[pair(far(ts[0]),far(ts[1])),pair(far(ts[3]),far(ts[2]))]
    if None in p: ok&=add('speed',False,'no steps to compare'); return False,say
    w=(p[0][1]+p[1][1])/2; ok&=add('speed',w>=1000 and min(p[0][1],p[1][1])>0 and min(p[0][2],p[1][2])>0,'per step at the same mix: wait %.0f and %.0f us less (mean %.0f, at least 1,000), median step %.2f and %.2f ms less, RAM experts %.1f and %.1f fewer'%(p[0][1],p[1][1],w,p[0][2],p[1][2],p[0][0],p[1][0]))
    return ok,say
OLD="RUN CHECK: chat-auto-1m: nothing in the log matches its \"active\" text 'SPEC STACK slots per card'"
def runs(fs,ts,cards):   # (name, rc) of the last line of CARD-LOG.tsv for each log
    ok=len({os.path.realpath(f) for f in fs})==4 and len(set(ts))==4; say=[('PASS' if ok else 'FAIL')+' four different logs']
    for i,(f,t) in enumerate(zip(fs,ts)):
        q=[x for x in cards if len(x)>7 and os.path.realpath(x[7])==os.path.realpath(f)]; n,rc=(q[-1][2],q[-1][4]) if q else ('?','no entry in CARD-LOG.tsv'); c=[l for l in t.splitlines() if l.startswith('RUN CHECK: ')]; g=rc=='rc=0' and c==['RUN CHECK: the change was active']; x=''
        if not g and (n,rc,c)==('cs1_s36','rc=90',[OLD]) and i in (0,3): g=True; x=' only because the old "active" text of the proof does not exist in the s36 arm; the program itself ended well'
        ok&=g; say.append(f'{"PASS" if g else "FAIL"} log {i+1} {n}: {rc}{x}'+('' if g else f' {c}'))
    return ok,say
def told(ts):
    for i,t in enumerate(ts): print(f'TOLD log {i+1}:',*re.findall(r'^peak memory C.*$',t,re.M)[-1:] or ['no temperatures'],'|',' '.join(f'{c}.{m}@{n} {s}' for c,m,n,s in re.findall(r'TABLE chat (\d+) message (\d+) \| context (\d+) \|.*?([\d.]+) tok/s',t)),'| lowest free',*re.findall(r'SPEC-MEMORY lowest: (-?\d+)',t))
def test():
    base=open('/srv/dev/projects/ds41-iq1m/main/work/cards/ms1_r1c.log',errors='replace').read(); m=r1(); bad=0
    def auto(t,cut=2500,n=140):
        t=t.replace('of 36 36 36 in card','of %d %d %d in card'%(n,n,n)).replace('filled at the end 36 36 36','filled at the end 140 140 140'); t='SPEC STACK slots per card 140: 48 of 4546560 bytes and 92 of 2498560 bytes (card 1: full ones)\n'+t
        t=re.sub(r'(\d):(\d+)/([\d.]+)/(\d+)',lambda x:f'{x[1]}:{x[2]}/{x[3]}/{max(0,int(x[4])-cut)}',t); return re.sub(r'(median ms by rows=)([\d.,]+)',lambda x:x[1]+','.join('%.2f'%(float(y)-cut/1000) for y in x[2].split(',')),t)
    A=auto(base)
    cases=[('good',[base,A,A,base],True),('no saving',[base,auto(base,0),auto(base,0),base],False),('900 us',[base,auto(base,200),auto(base,200),base],False),('arms exchanged',[A,base,base,A],False),('one pair slower',[base,A,auto(base,-300),base],False),
      ('other number of slots',[base,auto(base,2500,99),A,base],False),('memory under the limit',[base,re.sub(r'lowest: \d+','lowest: 60000000',A),A,base],False),('state check failed',[base,A,re.sub(r'(CHECK state of chat 2 .*): PASS',r'\1: FAIL',A),base],False),
      ('chat 2 missing',[base,re.sub(r'^MEASURED SPEC counts chat .*\n','',A,flags=re.M),A,base],False),('slots not filled',[base,A.replace('filled at the end 140 140 140','filled at the end 140 125 140'),A,base],False),('cut log',[base,A[:len(A)//2],A,base],False)]
    for n,ts,want in cases:
        ok,say=judge(ts,m.read); print('ok  ' if ok==want else 'WRONG',n,'' if ok==want else say); bad+=ok!=want
    P=['/x/%d.log'%i for i in range(4)]; new='\nRUN CHECK: the change was active\n'; T=[str(i)+new for i in range(4)]; first=['0\n'+OLD]+T[1:]; card=lambda n,rc:[['','clctx',n[i],'',rc[i],'','',P[i]] for i in range(4)]; N=['cs1_s36','b','c','d']; Z=['rc=0']*4; W=['rc=90']+Z[1:]
    for n,f,ts,cards,want in (('all rc=0',P,T,card(N,Z),True),('cs1_s36 with the old text',P,first,card(N,W),True),('same file twice',[P[0],P[1],P[1],P[3]],[T[0],T[1],T[1],T[3]],card(N,Z),False),('same content, other name',P,[T[0],T[1],T[1],T[3]],card(N,Z),False),('not in CARD-LOG',P,T,card(N,Z)[1:],False),
      ('rc=75',P,T,card(N,['rc=0','rc=75','rc=0','rc=0']),False),('rc=90 of another run',P,first,card(['x']+N[1:],W),False),('cs1_s36 with a second complaint',P,[first[0]+'\nRUN CHECK: the program went back']+T[1:],card(N,W),False),('cs1_s36 as an auto log',[P[1],P[0],P[2],P[3]],[T[1],first[0],T[2],T[3]],card(N,W),False)):
        ok,say=runs(f,ts,cards); print('ok  ' if ok==want else 'WRONG','runs:',n,'' if ok==want else say); bad+=ok!=want
    print('PASS test' if not bad else 'FAIL test'); return bad
if sys.argv[1:]==['test']: sys.exit(1 if test() else 0)
if len(sys.argv)!=5: sys.exit(__doc__)
T=[open(f,errors='replace').read() for f in sys.argv[1:]]; good,first=runs(sys.argv[1:],T,[l.rstrip('\n').split('\t') for l in open('/srv/dev/projects/ds41-iq1m/CARD-LOG.tsv',errors='replace')]); print('\n'.join(first)); ok,say=judge(T,r1().read); ok=ok and good; print('\n'.join(say)); told(T); print('RESULT','PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
