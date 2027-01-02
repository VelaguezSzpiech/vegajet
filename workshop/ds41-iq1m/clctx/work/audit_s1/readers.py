import sys,re,io,contextlib
Q='/srv/dev/projects/ds41-iq1m/clrace3/work/ms1/'; sys.dont_write_bytecode=True; sys.path.insert(0,Q)
import r1_read,r2_read
for m in (r1_read,r2_read): m.test()
# the good text of each test, taken out of its own test()
def good(mod):
    keep=[]; f=mod.read
    def spy(t): keep.append(t); return f(t)
    mod.read=spy
    with contextlib.redirect_stdout(io.StringIO()): mod.test()
    mod.read=f; return keep[0]
g1,g2=good(r1_read),good(r2_read)
def t(mod,g,name,a,b,count=1,expect=False):
    assert a in g,(name,a); r=mod.read(g.replace(a,b,count))[0]; bad=[x[0] for x in r if not x[1]]; ok=(not bad)==expect; print('ok  ' if ok else 'LOOK',name,'-> fails:',bad)
AT='p1m@1047744'
t(r2_read,g2,'r2 slots named','(slots default','(slots named'); t(r2_read,g2,'r2 p8 named','p8 (default)','p8 (named)')
t(r2_read,g2,'r2 one reading group of 36 lost (33 left)','33 readings','33 readings',expect=True)
t(r2_read,g2,'r2 order of passes changed','SPEC DIAG dspark-lazy-prune ','SPEC DIAG plain-again ')
t(r2_read,g2,'r2 slot counts of a pass wrong (lent 0 / other usable)','peak memory C','MEASURED SPEC-SLOTS plain x: usable 36 per card\npeak memory C',expect=False)
t(r2_read,g2,'r2 drafts all like plain: no replay needed',f'MEASURED SPEC-EQUAL dspark-lazy-prune {AT} equal=16/192 FAIL\nMEASURED SPEC-TIE dspark-lazy-prune {AT} token 16 plain 660 draft arm 59275: NEAR TIE | x',f'MEASURED SPEC-EQUAL dspark-lazy-prune {AT} equal=192/192 PASS',9,True)
h=g2.replace(f'MEASURED SPEC-EQUAL dspark-lazy-prune {AT} equal=16/192 FAIL\nMEASURED SPEC-TIE dspark-lazy-prune {AT} token 16 plain 660 draft arm 59275: NEAR TIE | x',f'MEASURED SPEC-EQUAL dspark-lazy-prune {AT} equal=192/192 PASS'); h=re.sub(r'MEASURED SPEC-PROBE plain-[AB] .*\n','',h)
print('r2 both drafts equal plain, so the program replays nothing -> fails:',[x[0] for x in r2_read.read(h)[0] if not x[1]])
h=g2.replace('MEASURED SPEC-PROBE CARDS',f'MEASURED SPEC-PROBE dspark-lazy-prune {AT}: 5 of 9 steps compared with dspark-lazy-prune, first difference in step 0 (0 = none) EQUAL\nMEASURED SPEC-PROBE CARDS',1)
print('r2 second draft pass cut its steps differently, common part equal -> fails:',[x[0] for x in r2_read.read(h)[0] if not x[1]])
t(r2_read,g2,'r2 program printed FAIL at its end','peak memory C','MEASURED SPEC-SLOTBITS x FAIL\nSPEC draft part FAIL: something\nprefill comparison FAIL\npeak memory C')
t(r1_read,g1,'r1 slots of card 0 filled 0','filled at the end 36 36 36','filled at the end 0 36 36'); t(r1_read,g1,'r1 stack line says named','SPEC MATRICES','SPEC STACK slots per card 36 (named)\nSPEC MATRICES',expect=True)
t(r1_read,g1,'r1 KL over the limit but PASS printed','KL 0.00082','KL 0.40000'); t(r1_read,g1,'r1 gap over the limit but PASS printed','gap 0.000: PASS','gap 0.900: PASS')
