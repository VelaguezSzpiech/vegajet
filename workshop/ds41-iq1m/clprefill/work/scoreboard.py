#!/usr/bin/env python3
"""scoreboard.py LOG... [--test] : levels of real prose from the logs of `iq --spec` (VJ_SPEC_STEP_LOG=1), per WORD and per version. No verdict, no comparison, no claim.
Every number is summed from the SPEC STEP lines and checked against the program's own totals. A log that is not whole is refused (exit 1) and nothing of it is printed.
FREE = the arm wrote its own words = a writing speed. SAME = it was held to the words of the plain pass: NO writing speed, never put it on the scoreboard as one.
Columns per word: ms = whole pass / words; wall = inside the steps; target = main model without Engram; fetch = experts from RAM; wait = for them; engram = wait for Engram rows."""
import re,sys
from pathlib import Path
STEP=re.compile(r'^SPEC STEP (\S+) (\S+) s=(\d+) rows=(\d) keep=(\d+) wall=([\d.]+)ms target=([\d.]+)ms eng=([\d.]+)ms.*? ram=(\d+) ram_wait=(\d+)us')
HEAD=re.compile(r'^MEASURED SPEC (\S+) (\S+) prompt=(\d+) tokens=(\d+) steps=(\d+).*? ms/token=([\d.]+) tok/s=([\d.]+)')
CNT=re.compile(r'^MEASURED SPEC counts (\S+) (\S+): .*?; per word RAM experts ([\d.]+), wait (\d+) us')
DIAG=re.compile(r'^SPEC DIAG (\S+) (\S+): .*? cold_misses=(\d+) .*?opt_m1=(\S+) opt_m6=(\S+)')
P8=1<<63; CSAROWS=1<<53; AHEAD=1<<2   # csarows does nothing in one row; engram-ahead belongs to the arm
NAMES=[('staging',0x2000df597ffa,0x20005f5b5ffa),('new default',0x7422000df597ffa,0x476228125f5b5ffa),('long kernels, not the new ones',0x7022000df597ffa,0x70220005f5b5ffa)]
BUILT='real tail on a built state'   # iq_far_state: front n20k repeated 51 times and turned to its places, then 12,288 real prose words
STACK='whole stack = new default + VJ_IQ_CACHE_SLOTS=auto + VJ_IQ_CACHE_SPLIT=64:2498560 (188 slots) + p8 matrices'
NOPROSE='built state, tail is man pages'; NOVEL='built state, tail is a novel' # pn1m: novel/novel.sh
READ=22016   # longest text that was ever really read and kept: 20,480 words and the 1,536 behind them
def context(place,prompt): return 'really read' if prompt<=READ else NOVEL if place.startswith('pn1m@') else BUILT if re.match(r'p(1m|256k)@',place) else NOPROSE if place.startswith('m1m@') else 'NOT KNOWN how it was made'
class Refused(Exception): pass
def version(m1,m6,slots,stored=False):
    p8=bool(m1&m6&P8) or stored; a,b=m1&~P8&~CSAROWS&~AHEAD,m6&~P8&~AHEAD
    n=next((n for n,x,y in NAMES if a==x&~CSAROWS and b==y),f'{m1:#x}/{m6:#x}')
    return ('whole stack' if n=='new default' and p8 and slots>=188 else n+(' + p8' if p8 else ''))+f', {slots} slots'
def read(path,text=None):
    t=text if text is not None else Path(path).read_text(errors='replace'); L=t.split('\n')
    if 'MEASURED phase work_s=' not in t: raise Refused('the program did not reach its end (no work_s)')
    if text is None and not re.search(r'^peak memory C',t,re.M): raise Refused('the run did not end (no temperature line)')
    late={}   # per text, since 26 Dec after scoresh_on / scoresh_stack: passes that found no time
    for m in re.finditer(r'^SPEC LONG no time for arm (-?\d+) at (\S+)',t,re.M): late.setdefault(m[2],[]).append(m[1])
    if (m:=re.search(r'^MEASURED SPEC-CARDS .* FAIL$',t,re.M)): raise Refused('cards differ from the host: '+m[0])
    loaded=t.find('MEASURED SPEC draft loaded'); arms=[int(x) for x in re.findall(r'^SPEC ARMS: plain and (\d+) arms',t[loaded:],re.M)] if loaded>=0 else []
    if not arms: raise Refused('no list of arms behind the loading of the draft model')
    s=re.findall(r'cache_slots=(\d+)',t); slots=int(s[-1]) if s else 0
    if not slots: raise Refused('number of slots not in the log')
    m=re.search(r'^SPEC MATRICES VJ_IQ_DENSE_P8=(\d): (\d+) (\d+) (\d+) matrices',t,re.M); stored=bool(m) and m[1]=='1'   # stored as p8 at loading: no switch shows it
    if stored and (m[2],m[3],m[4])!=('120',)*3: raise Refused(f'p8 matrices asked for, but the cards have {m[2]} {m[3]} {m[4]} of 120')   # q_b, output_a, output_b of 40 layers
    out=[]; steps=[]
    for l in L:
        if l.startswith('SPEC STEP '):
            m=STEP.match(l)
            if not m: raise Refused('step line without RAM or Engram fields: '+l[:120])
            steps.append(m)
        elif (m:=HEAD.match(l)):
            name,place,prompt,words,n=m[1],m[2],int(m[3]),int(m[4]),int(m[5]); w=f'{name} {place}'
            if len(steps)!=n or [int(x[3]) for x in steps]!=list(range(1,n+1)): raise Refused(f'{w}: {len(steps)} step lines, the program counted {n}')
            if any(x[1]!=name or x[2]!=place for x in steps): raise Refused(f'{w}: step lines of another pass')
            if sum(int(x[5]) for x in steps)!=words or not words: raise Refused(f'{w}: kept words do not add up to {words}')
            f=lambda k:sum(float(x[k]) for x in steps)/words
            p=dict(name=name,place=place,prompt=prompt,words=words,steps=n,ms=float(m[6]),wall=f(6),target=f(7),engram=f(8),fetch=f(9),wait=f(10)/1000,same='-sametext' in name,plain=name.startswith('plain'))
            if p['wall']>p['ms']*1.002+.01: raise Refused(f'{w}: steps longer than the pass')
            out.append(p); steps=[]
        elif (m:=CNT.match(l)):
            p=out[-1] if out else None
            if not p or (p['name'],p['place'])!=(m[1],m[2]) or abs(p['fetch']-float(m[3]))>.006 or abs(p['wait']*1000-float(m[4]))>1.5: raise Refused(f'{m[1]} {m[2]}: RAM fetches or wait of the step lines are not the program\'s own totals')
            p['counted']=True
        elif (m:=DIAG.match(l)):
            p=out[-1] if out else None
            if not p or (p['name'],p['place'])!=(m[1],m[2]): raise Refused('SPEC DIAG without its pass')
            z=re.search(r'-s(\d+)',m[1]); z=int(z[1]) if z else slots
            u=re.search(rf'^MEASURED SPEC-SLOTS {re.escape(m[1])} {re.escape(m[2])}: usable (\d+)',t,re.M); z=int(u[1]) if u else z
            p['version']=version(int(m[4],16),int(m[5],16),z,stored)
    if steps: raise Refused('step lines without the total of their pass')
    if any('version' not in p or 'counted' not in p for p in out): raise Refused('a pass without its switches or RAM totals')
    places={}
    for p in out: places.setdefault(p['place'],[]).append(p['name'])
    for k in list(late)+re.findall(r'^SPEC PACED text (\S+):',t,re.M): places.setdefault(k,[])
    need=1+sum(arms); open_=[]
    for k,v in places.items():
        if len(v)>need or (len(v)<need)!=(len(late.get(k,[]))>0) or len(v)+len(late.get(k,[]))!=need: raise Refused(f'{k}: {len(v)} passes and {len(late.get(k,[]))} without time, the arms make {need}')
        if len(v)<need: open_.append(f'{k} ({len(v)} of {need} passes, {Path(path).stem})')
    out=[p for p in out if len(places[p['place']])==need]
    if not out: raise Refused('no text with all its passes'+(': '+', '.join(open_) if open_ else ''))
    return out,open_
def table(ps):
    g={}
    for p in ps: g.setdefault((p['prompt'],p['place'],p['version'],'plain' if p['plain'] else 'drafted','SAME' if p['same'] else 'FREE'),[]).append(p)
    r=[]
    for (n,place,v,mode,kind),x in sorted(g.items(),key=lambda a:a[0]):
        w=sum(p['words'] for p in x); q=lambda k:sum(p[k]*p['words'] for p in x)/w
        sp=[1000/p['ms'] for p in x]; r.append(dict(place=place,prompt=n,version=v,mode=mode,kind=kind,passes=len(x),speed=1000/q('ms'),lo=min(sp),hi=max(sp),per=w/sum(p['steps'] for p in x),**{k:q(k) for k in ('ms','wall','target','fetch','wait','engram')}))
        r[-1].update({k+'_r':(min(p[k] for p in x),max(p[k] for p in x)) for k in ('fetch','wait')})
    return r
def show(r,open_=()):
    print(f'{"place":18}{"context":31}{"version":46}{"mode":9}{"text":6}{"n":>2} {"tok/s":>6} {"range":>13} {"ms":>6} {"wall":>6} {"target":>6} {"fetch":>6} {"range":>12} {"wait ms":>7} {"range":>10} {"engram":>6} {"w/step":>6}')
    for x in r: print(f'{x["place"]:18}{context(x["place"],x["prompt"]):31}{x["version"]:46}{x["mode"]:9}{x["kind"]:6}{x["passes"]:2} {x["speed"]:6.1f} {x["lo"]:6.1f}-{x["hi"]:<6.1f} {x["ms"]:6.2f} {x["wall"]:6.2f} {x["target"]:6.2f} {x["fetch"]:6.2f} {x["fetch_r"][0]:5.2f}-{x["fetch_r"][1]:<6.2f} {x["wait"]:7.2f} {x["wait_r"][0]:4.2f}-{x["wait_r"][1]:<5.2f} {x["engram"]:6.2f} {x["per"]:6.2f}')
    for o in open_: print('INCOMPLETE, not in the table:',o)
    if any(x['kind']=='SAME' for x in r): print('SAME = held to the words of the plain pass: compares versions, NO writing speed.')
    if any(context(x['place'],x['prompt']) in (BUILT,NOVEL) for x in r): print('LIMITATION: "'+BUILT+'": 12,288 real prose words (one text) behind a real 20,480-word text repeated 51 times. No text of 1M words was ever read. A speed on this input, not proved for a really read 1M text.')
    if any('whole stack' in x['version'] for x in r): print(STACK)
    print('Levels only. Passes of one load share its heat and its order; nothing here says that one version is faster.')
def test():
    assert version(0x87422000df597ffa,0xc76228125f5b5ffa,188)=='whole stack, 188 slots' and version(0x7422000df597ffa,0x476220125f5b5ffa,36).startswith('0x')  # one switch missing = no name
    assert context('p1m@1047744',1047744)==BUILT and context('pn1m@1047744',1047744)==NOVEL and context('p-trial',1200)==context('p12k_on@12480',12480)=='really read' and context('m1m@1047744',1047744)==NOPROSE and context('new@300000',300000).startswith('NOT KNOWN')
    base=Path(__file__).parent; good=(base/'cards/comb1m_a.log').read_text(errors='replace'); n=0
    def bad(what,t):
        nonlocal n
        if t==good: raise SystemExit(f'TEST FAIL: {what}: fault not planted')
        try: read('x',t)
        except Refused as e: n+=1; print('refused:',what,'|',str(e)[:110]); return
        raise SystemExit(f'TEST FAIL: {what} was accepted')
    assert len(read('x',good)[0])==7
    step=re.findall(r'^SPEC STEP .*\n',good,re.M); head=re.findall(r'^MEASURED SPEC dspark\S+ \S+ prompt=.*\n',good,re.M); cnt=re.findall(r'^MEASURED SPEC counts .*\n',good,re.M)
    bad('cut log',good[:good.index('MEASURED phase work_s=')]); bad('one step line gone',good.replace(step[250],'',1))
    bad('no RAM field',good.replace(step[5],re.sub(r' ram=.*',"",step[5]),1)); bad('other fetch count',good.replace(step[5],re.sub(r' ram=\d+',' ram=99',step[5]),1))
    bad('other wait',good.replace(step[5],re.sub(r'ram_wait=\d+','ram_wait=99999',step[5]),1)); bad('other kept words',good.replace(step[200],re.sub(r'keep=\d+','keep=9',step[200]),1))
    bad('total of a pass gone',good.replace(head[-1],'',1)); bad('RAM totals gone',good.replace(cnt[2],'',1)); bad('no time for an arm that ran',good+'SPEC LONG no time for arm 41 at p1m@1047744\n')
    bad('cards differ',re.sub(r'(SPEC-CARDS .*)PASS',r'\1FAIL',good,count=1)); bad('no switches',re.sub(r'^SPEC DIAG .*\n','',good,count=1,flags=re.M))
    i=good.index(step[-1]); k=good.rfind('SPEC STEP',0,good.index(head[-1])); a=good.index(re.search(rf'^SPEC STEP \S+ \S+ s=1 .*$',good[good.index(head[-2]):],re.M)[0],good.index(head[-2])); z=good.index('MEASURED SPEC-SLOTS',good.index(head[-1])); bad('a whole pass gone',good[:a]+good[z:])
    line='SPEC MATRICES VJ_IQ_DENSE_P8=1: 120 120 120 matrices per card have a p8 form, the only one: every step reads p8\n'; assert version(0x7422000df597ffa,0x476228125f5b5ffa,188,True)=='whole stack, 188 slots' and version(0x7422000df597ffa,0x476228125f5b5ffa,188)=='new default, 188 slots'
    assert all('p8' in p['version'] or 'stack' in p['version'] for p in read('x',line+good)[0]); bad('p8 asked for, none on a card',line.replace('120 120 120','120 0 120')+good); bad('a card with part of its p8 matrices',line.replace('120 120 120','120 119 120')+good)
    # per text: the third text of these two runs lost passes to the time limit; the other two stay, it is named
    for f,full,has in (('scoresh_on',6,1),('scoresh_stack',5,3)):
        s=(base/f'cards/{f}.log').read_text(errors='replace'); o,w=read(f,s); assert {p['place'] for p in o}=={'p-trial','p-anne'} and len(o)==2*full and w==[f'p-immensee ({has} of {full} passes, {f})'],(f,w)
        k=s.index('SPEC LONG no time for arm'); bad(f+': a missing pass that nobody names',s[:k]+s[s.index('\n',k)+1:])
        for only in ('p-trial','p-anne'): # every text loses its last pass: nothing left
            h=[m for m in re.finditer(rf'^MEASURED SPEC \S+ {only} prompt=.*$',s,re.M)][-1]; g=[m for m in re.finditer(rf'^SPEC STEP \S+ {only} s=1 ',s,re.M)][-1]; e=s.index('SPEC-CARDS',h.start()); e=s.index('\n',e)+1; s=s[:g.start()]+f'SPEC LONG no time for arm 41 at {only}\n'+s[e:]
        bad(f+': no text whole',s)
    # the coordinator's numbers of 26 Dec 11:17 (HANDOFF.md): tok/s, fetches and wait per word; pooled over the passes where they are
    want=[('cards/comb1m_a.log','long','plain',55.9,10.54,2.88),('cards/comb1m_b.log','long','plain',63.8,2.98,.81),('cards/comb1m_a.log','whole','drafted',90.6,3.76,1.01),('cards/comb1m_b.log','whole','drafted',85.1,3.26,.91),
          ('cards/comb12_a.log','long','plain',69.1,3.39,.89),('cards/comb12_b.log','long','plain',71.7,1.43,.41),('../../clctx/work/cards/kern1m_a.log','new','drafted',75.7,12.31,3.13)]
    far=0
    for f,v,mode,*w in want:
        x=[x for x in table(read(base/f)[0]) if x['version'].startswith(v) and x['mode']==mode]; assert len(x)==1,(f,v,mode,len(x)); x=x[0]; d=[x['speed'],x['fetch'],x['wait']]; ok=abs(d[0]-w[0])<=.35 and abs(d[1]-w[1])<=.02 and abs(d[2]-w[2])<=.02; far+=not ok
        print('same as HANDOFF' if ok else 'DIFFERS FROM HANDOFF',f,v,mode,'here %.1f %.2f %.2f'%tuple(d),'there',w)
    print(f'TEST: {n} planted faults refused; {len(want)-far} of {len(want)} lines agree with HANDOFF.md'); return far
if __name__=='__main__':
    if '--test' in sys.argv: sys.exit(1 if test() else 0)
    ps=[]; open_=[]; rc=0
    for f in sys.argv[1:]:
        try: a,b=read(f); ps+=a; open_+=b
        except (Refused,OSError) as e: print(f'REFUSED {f}: {e}'); rc=1
    if ps: show(table(ps),open_)
    sys.exit(rc or (0 if ps else 2))
