import sys,re,io,contextlib
Q='/srv/dev/projects/ds41-iq1m/clrace3/work/ms1/'; sys.dont_write_bytecode=True; sys.path.insert(0,Q)
import r1_read,r2_read as R
for m in (r1_read,R): m.test()
keep=[]; f=R.read
def spy(t): keep.append(t); return f(t)
R.read=spy
with contextlib.redirect_stdout(io.StringIO()): R.test()
R.read=f; g=keep[0]; AT=R.AT
OPEN=[x for x in keep if R.verdict(f(x)[0])=='OPEN']; print('good text',R.verdict(f(g)[0]),'; OPEN texts in its test',len(OPEN))
N='opt_m6=0x476228125f5b5ffa'
faults=[('memory low','lowest: 400000000','lowest: 60000000'),('reading failed',' 0 failed',' 2 failed'),('35 readings','36 readings','35 readings'),('own end FAIL','prefill comparison PASS','prefill comparison FAIL'),('cards differ','PASS\nMEASURED SPEC','FAIL\nMEASURED SPEC'),('plain not equal','192/192 PASS','90/192 FAIL'),
 ('plain-again partly compared','191 of 191 steps','40 of 191 steps'),('plain-again no partner','MEASURED SPEC-PROBE plain-again','x'),('differs','in step 0 (0 = none) EQUAL','in step 3 (0 = none) DIFFERS'),('switches',N,'opt_m6=0x20005f5b5ffa'),('no peak line','peak memory C','x'),('no time','MEASURED phase','SPEC LONG no time to replay x\nMEASURED phase'),('guard','MEASURED phase','CARD GUARD cut\nMEASURED phase'),
 ('named slots','(slots default','(slots named'),('JUMP','NEAR TIE','JUMP'),('verdict missing','MEASURED SPEC-TIE','x'),('arm leaves its words','arm repeats its timed words','arm leaves its timed words at 3'),('draft line missing',f'MEASURED SPEC-EQUAL dspark-lazy-prune {AT}','x'),
 ('draft leaves at word 0, no verdict',f'MEASURED SPEC-EQUAL dspark-lazy-prune {AT} equal=192/192 PASS',f'MEASURED SPEC-EQUAL dspark-lazy-prune {AT} equal=0/192 FAIL'),('replay of 5 of 9 steps now 0 of 9','5 of 9','0 of 9'),('probe says not complete','MEASURED phase',f'SPEC-PROBE plain {AT}: 3 steps seen by the probe, 4 taken: the comparison is NOT COMPLETE\nMEASURED phase'),('program crashed in the middle','MEASURED phase',None)]
slip=0;k=0
for i,t in enumerate(OPEN):
    for n,a,b in faults:
        if a not in t: continue
        x=t[:t.index(a)] if b is None else t.replace(a,b,1); v=R.verdict(f(x)[0]); k+=1
        if v!='FAIL': slip+=1; print('SLIPS as',v,'OPEN text',i,n)
print(k,'faults in OPEN texts,',slip,'not FAIL')
t=g.replace(f'MEASURED SPEC-EQUAL dspark-lazy-prune {AT} equal=16/192 FAIL',f'MEASURED SPEC-EQUAL dspark-lazy-prune {AT} equal=192/192 PASS')
# plain-A compared with a pass other than plain; good text: what was compared bit for bit of the draft steps?
print([x for x in f(g)[0] if x[0]=='own steps'])
if len(sys.argv)>1:
    s=open(sys.argv[1],errors='replace').read(); name=re.search(r'^MEASURED SPEC-EQUAL \S+ (\S+) equal',s,re.M)[1]; s=s.replace(' '+name,' '+AT).replace(':'+name,':'+AT); print('stand-in log of the real program, text',name)
    for l in s.split('\n'):
        if re.search('PROBE|SPEC-EQUAL|SPEC-TIE|SPEC-REPLAY',l) and not l.startswith('SPEC STEP'): print('   ',l[:170])
    for x in f(s)[0]: print({True:'PASS',False:'FAIL',None:'OPEN'}[x[1]],x[0],x[2][:200])
