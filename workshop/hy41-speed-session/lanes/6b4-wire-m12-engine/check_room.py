#!/usr/bin/env python3
from pathlib import Path
# Reuse 0B's pipe/metadata-only invocation, not the original suite or binaries.
base=Path(__file__).resolve().parent
s=(base.parent/'0b-admission/check_room.py').read_text().split("(root/'cpu/transcript.log').write_text")[0]
exec(s.replace("(exe,root/'calc_admission')", "(exe,)"))
(root/'cpu/transcript.log').write_text('')
for c,m,ctx,f,g in [(2,8,483200,314661632,313254656),(3,12,298112,314981120,312870656),(4,12,234496,316967424,314190336),(2,0,491392,315855872,314467328),(3,0,309120,315798528,313678848),(4,0,242816,316030720,313216768)]:
    extra={'HY41_WIDE_ROWS':str(m),'HY41_WIDE_SPEC':'1'}
    r=run(c,ctx,extra=extra)
    assert r.returncode==0 and 'BOUNDED_ROOM' in r.stdout,(r.stdout,r.stderr)
    actual=re.findall(r'CPU rank=(\d+) sum=(\d+) expected=(\d+)',r.stdout)
    free=[cap-int(t) for i,s,t in actual if int(s)+526080==int(t)]
    assert len(free)==3 and min(free)==free[0]==f,(free,f)
    n=run(c,ctx+128,extra=extra);reject(n)
    assert f'private room rank=0 taken={cap-g} required_free={floor} capacity={cap}' in n.stderr,n.stderr
    print('PASS',c,m,ctx,free,'next rejected',g)
    if not m: assert run(c,ctx).stdout==r.stdout
assert 'speculation=0' in run(extra={'HY41_WIDE_ROWS':'8','HY41_WIDE_SPEC':'0'}).stdout
assert 'speculation=1' in run(extra={'HY41_WIDE_ROWS':'12'}).stdout
reject(run(extra={'HY41_WIDE_ROWS':'8','HY41_WIDE_SPEC':'invalid'}))
for m in ['1','4','7','08','9','13','xyz']:reject(run(extra={'HY41_WIDE_ROWS':m}))
print('PASS',calls,'admission probes')
