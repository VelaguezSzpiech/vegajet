# cpu.py : writes cpu.log from the logs of the merged build's CPU checks; stops if one of them is not as it must be
import re,subprocess
D='/srv/dev-bulk/builds/ds41-iq1m-clctx/all2/'; R=lambda f:open(D+f).read(); o=[f'build {R("commit").strip()} of iq1m/clctx-all, empty diff']
t=R('tests.log'); rc=re.findall(r'^(test_\w+) rc=(\d+)',t,re.M); assert len(rc)>=13 and all(x[1]=='0' for x in rc) and 'TESTSDONE' in t; o.append(f'PASS engine tests: {len(rc)} programs, all rc=0')
s=R('same_off.log'); assert s.count('| off PASS')==24 and 'FAIL' not in s and s.count(' PASS ')==96; o.append('PASS launch lists against 288ca59e, 1 to 6 rows at 1,200 / 12,480 / 262,200 / 1,047,920: all off; all off with the second copy; p8 + csarows; the same with p8 stored once: same launches in all 96 cases')
for f,p in (('lists.log','1,200 / 12,480 / 262,200 / 1,047,920'),('listsrun.log','262,064 / 1,047,856 (places of the run)')):
    l=R(f); n=24 if f=='lists.log' else 12; v=[x for x in l.splitlines() if re.match(r'   \d+\.\d (arm0|arm1|final):',x)]; ok=[x for x in v if re.search('order PASS.*lost PASS.*bounds PASS',x)]
    assert len(v)==len(ok)==3*n,(f,len(v),len(ok)); u=[x for x in l.splitlines() if 'in turn:' in x]; assert len(u)==n and not any('DIFFERENT' in x for x in u)
    a=re.findall(r'new launches in arm 0 (\d+)',l); assert a==['0']*n and l.count('lost FAIL')==1 and l.count('bounds FAIL')==1
    o.append(f'PASS launch lists, 1 to 6 rows at {p}: order, lost data and bounds in {len(v)} lists (off, on with the second copy, on stored once); no new kernel in arm 0; arms in turn launch what each launches alone; both must-refuse cases refused')
e=R('every.log').splitlines()[:-1]; assert len(e)==20 and all(x.count('PASS')==3 and 'FAIL' not in x for x in e); o.append('PASS every switch on, gudeal and downtoks included, 2 to 6 rows at 1,200 / 12,480 / 262,064 / 1,047,856: order, lost data and bounds in 20 lists')
g=subprocess.run(f'{D}gate {D}mod/*.hsaco 2>&1; python3 {D}../all/tests/address_halves_check.py {D}mod/*.hsaco | tail -1',shell=True,capture_output=True,text=True).stdout; assert g.count('hsaco gate PASS')==229 and 'gate FAIL' not in g and '0 wrong' in g; o+=['PASS module gate: 229 files',g.strip().splitlines()[-1]]
o.append('Values of the kernels: unchanged objects, CPU comparisons in clctx/work/idx/cpu.log, idx/cutcpu.log, csa64/rows_cpu.log, clprefill/work/dq/cpu2.log; bit equality of whole steps on the cards in idx1b, dmodel2, dmodel256, hill2')
open('/srv/dev/projects/ds41-iq1m/clctx/work/all/cpu.log','w').write('\n'.join(o)+'\n'); print('\n'.join(o))
