import importlib.util,subprocess,time
s=importlib.util.spec_from_file_location('c','/srv/dev/projects/gpuq-noreset/cardreset.py'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
A,B,C=m.CARDS; pf=lambda c:f'1.0 h kernel: amdgpu {c}: Queue preemption failed for queue with doorbell_id: 1'; bl='1.0 h kernel: gpuq_noreset: FULL CARD RESET BLOCKED, the card needs'
q=lambda c:f'1.0 h kernel: amdgpu {c}: Queues reset on process x tid 1'; ok=lambda c:f'1.0 h kernel: amdgpu {c}: GPU reset(1) succeeded!'
assert m.scan([])==(set(),set()); assert m.scan([pf(A),q(A)])==(set(),set()); assert m.scan([pf(A),q(A),pf(B),bl])==({B},set())
assert m.scan([pf(A),pf(B),bl,bl])==({A,B},set()); assert m.scan([pf(A),bl,pf(A),bl,ok(A)])==(set(),{A}); assert m.scan([pf(A),bl,ok(A),pf(A),bl])==({A},set())
real=m.kernel(); cut=[l for l in real if float(l.split()[0])<time.mktime((2026,12,25,1,45,0,0,0,-1))]; assert m.scan(cut)==({A},set()); assert m.scan(real)==(set(),{A})
b=m.boot(); n=time.time(); e=lambda c,r,ago,bt=b:dict(at=n-ago,card=c,result=r,boot=bt)
assert m.refuse(A,[],n) is None; assert m.refuse(A,[e(A,'started',90),e(A,'works',60)],n) is None; assert m.refuse(A,[e(A,'started',90)],n); assert m.refuse(A,[e(A,'started',90),e(A,'failed',80)],n)
assert m.refuse(A,[e(A,'failed',80,'old')],n) is None; assert m.refuse(A,[e(A,'started',900),e(A,'works',800),e(A,'started',700),e(A,'works',600)],n); assert m.refuse(B,[e(A,'started',90),e(A,'failed',80)],n) is None
assert m.refuse(A,[x for i in range(6) for x in (e(B,'started',9000+i),e(B,'works',9000+i))],n)
h=m.settings(A); assert m.health(A,h)==[],m.health(A,h); assert m.health(A,{**h,'cap':'1'})
print('ALL PASS')
