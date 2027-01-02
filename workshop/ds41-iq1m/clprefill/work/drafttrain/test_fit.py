# test_fit.py: the refusals and the three rules of fit.py, with planted faults. No model, no recording.
import sys,os,json,io,contextlib; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); os.sched_setaffinity(0,{12}); import fit; from pathlib import Path
bad=0
def want(x,what):
    global bad; bad+=not x; print('PASS' if x else 'FAIL',what)
def refused(names,there,texts=None):
    keep=fit.H2
    if texts is not None: d=Path('/dev/shm/clprefill/tf'); d.mkdir(exist_ok=True); (d/'texts.json').write_text(json.dumps(texts)); fit.H2=d
    try: fit.unseen_ok(names,there); return ''
    except SystemExit as e: return str(e)
    finally: fit.H2=keep
T=json.load(open(fit.H/'texts.json')); new=[o['name'] for o in T if o['part']=='unseen']; every=new+fit.OLD
want(len(new)==18 and len(every)==34 and not refused(every,every),'the 34 unseen texts are accepted'); want(len(fit.pick([(n,) for n in every],*fit.PROSE))==20 and len(fit.pick([(n,) for n in new],*fit.PROSE))==12,'20 prose texts, 12 of them new'); want(len(fit.pick([(n,) for n in every],'newcode','code'))==10,'10 code texts')
for part in ('train','settings'):
    x=[o['name'] for o in T if o['part']==part]; want(all('not marked unseen' in refused(every+[n],every+[n]) for n in x),f'each of the {len(x)} texts marked {part} is refused')
old=[dict(o,name=o['name'].replace('newcode','code')) for o in T]; want('the same' in refused(every,every,old),'planted: the names before the repair are refused')
want(all('record again' in refused(every,[m for m in every if m!=n]) for n in new if n.startswith('novel')),'a missing novel is refused'); want(not refused(every,[m for m in every if m!='newcode5']),'one other missing text is allowed'); want('record again' in refused(every,[m for m in every if m not in ('newcode5','chat3')]),'two are not'); want('record again' in refused([m for m in every if m not in ('answer5','chat3')],every),'nor two that nobody asked for'); want('twice' in refused(every+['prose1'],every),'a text twice is refused')
def verdict(p,h,c,spread=.02):
    row=lambda v,code:[(n,(v+(spread if i%2 else -spread)) if n.startswith(fit.PROSE) else 0.,2.,2.*(1+(code if n.startswith(('newcode','code')) else 0))) for i,n in enumerate(every)]
    with contextlib.redirect_stdout(io.StringIO()): return fit.rules(row(p,c),row(h,0),row(h,0))
want(verdict(.12,.08,0),'all three rules met'); want(not verdict(.09,.05,0),'rule 1: 9 % is too little'); want(not verdict(.12,.08,0,.9),'rule 1: range reaches below 0'); want(not verdict(.12,.13,0),'rule 2: no growth'); want(not verdict(.12,.08,-.012),'rule 3: code loses 1.2 %'); want(verdict(.12,.08,-.009),'rule 3: 0.9 % is allowed')
want(not refused(every,[m for m in every if not m.startswith('raw')]),'the two raw texts are not in the rules')
import random; r=random.Random(5); w=[r.randrange(9**5) for _ in range(300)]; want(fit.loops(w)==(None,0.),'a text without repeats'); want(fit.loops(w[:200]+w[150:170]*9)[0]==200,'planted: a loop of 20 words is seen from its first repeated piece on'); want(fit.loops(w[:290]+w[100:112])[0] is None,'one sentence said twice is no loop')
class Fake: pass
def left(name,ids): # load() with a planted text
    keep=fit.Text
    def text(n): t=Fake(); t.name=n; t.top=1; t.loop,t.repeats=fit.loops(ids); return t
    fit.Text=text
    try:
        with contextlib.redirect_stdout(io.StringIO()): return len(fit.load([name]))
    finally: fit.Text=keep
want(left('prose1',w)==1 and left('prose1',w[:200]+w[150:170]*9)==0,'planted: load() refuses the looped text and takes the other'); real=[n for n in ('novel14','novel16','novel18','novel20','paper2','paper6','paper8') if (fit.REC/(n+'.drec')).exists()]
with contextlib.redirect_stdout(io.StringIO()): a,b=len(fit.load(real)),len(fit.load(fit.OLD+[n for n in ('answer1','answer3','answer5','chat1','chat3','newcode1','newcode3','newcode5','paper4')]))
want(len(real)==7 and a==0,'the 7 looped recordings of load 1 are refused'); want(b==25,'the 16 old recordings and the 9 others of load 1 are accepted')
def base(c):
    try: return fit.base_names(c)
    except SystemExit as e: return str(e)
want(len(base(['all']))==35 and not set(base(['all']))&set(every),'base all: 31 training texts and 4 for settings, no unseen one'); want(all('REFUSED' in base([n]) and 'REFUSED' in base(['answer3',n]) for n in every),'planted: base refuses each of the 34 unseen texts')
calls=[]; keep=(fit.make_base,fit.load,fit.restore,fit.judge); fit.make_base=lambda n,tell=True: calls.append(('base',tell,len(n))); fit.restore=lambda r:r; fit.judge=lambda d,n: calls.append(('judge',d)) or [(x,.2,2.,2.4) for x in n]
def final(there,out): # the real final() on stand-ins
    calls.clear(); d=Path('/dev/shm/clprefill/tf'); d.mkdir(exist_ok=True); (d/'final.json').unlink(missing_ok=True); o,fit.OUT=fit.OUT,d; fit.load=lambda n:[type('T',(),{'name':x}) for x in n if x in there]
    try:
        with contextlib.redirect_stdout(io.StringIO()): fit.final(['A','h0','h1'])
        return list(calls)
    except SystemExit: return list(calls)
    finally: fit.OUT=o; (d/'final.json').unlink(missing_ok=True)
want(final([n for n in every if n!='novel14b'],0)==[],'a novel missing: final makes no score at all'); want(final(every,0)==[('base',False,34),('judge','A'),('judge','h0'),('judge','h1')],'final: base of the unseen texts first, without a word about it, then the three fits'); fit.make_base,fit.load,fit.restore,fit.judge=keep
def start(names,words,parts=['train']):
    t=[type('T',(),{'name':n,'ids':range(words+50),'p':50}) for n in names]
    try: fit.enough(t,parts); return True
    except SystemExit: return False
tr=fit.split('train')
want(len(tr)==31 and start(tr,440),'31 texts of 440 words may be fitted'); want(not start(tr,350),'planted: 10,850 words are too few'); want(start(tr[:21],700) and not start(tr[:20],700),'planted: 14,000 words, but 9 texts in one half (halves are made from the texts that are there)'); want(not start(tr,440,['train','settings']),'planted: train,settings is refused')
print('FAILED' if bad else 'ALL test_fit PASS'); sys.exit(bad>0)
