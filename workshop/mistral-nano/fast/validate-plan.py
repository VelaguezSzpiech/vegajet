import os,shutil,sys,struct,hashlib
from pathlib import Path
plan=Path('bench')/sys.argv[1]
lines=[s.split() for s in plan.read_text().splitlines() if s.strip()]
root=Path('/srv/ai/work/nano-fast/q8')
suite=""
extra=0
stop=0
source={plan,Path('freq64.ids'),root/'document.ids',Path('pi-fixture/manifest.json'),Path('bench/continuation.ids'),Path('validate-plan.py')}
dest=set()
def create(name):
    p=Path('bench')/name
    assert not p.exists() and p not in dest,str(p)
    dest.add(p)
for op,*args in lines:
    if op=='concise':
        assert len(args)==2 and 0<=float(args[0])<=1 and int(args[1]) in range(16)
        continue
    if op=='mass':
        assert args in [['0','0'],['80','0'],['100','0'],['80','1'],['100','1']]
        continue
    if op=='transport':
        assert args in (['q8'],['int8'])
        continue
    if op=='low':
        z=int(args[0]);assert 0<=z<4096 and not (z&28)
        continue
    if op=='shared':
        assert stop==1047552 and not args
        continue
    if op=='suite':
        assert args[0] in ('public','original')
        suite='' if args[0]=='original' else 'public-'
        continue
    if op=='pairs':
        assert args[0] in ('0','1')
        continue
    if op=='layers':
        assert int(args[0]) in range(16)
        continue
    if op=='variant':continue
    if op=='load':
        stop=int(args[0])
        assert stop in (8192,249984,524288,786432,1047552)
        for end in (8192,249984,524288,786432,1047552):
            if end<=stop:assert (root/(str(end)+'.prefix')).is_file()
        continue
    name,c,m,n,exact=args
    c,m,n,exact=map(int,(c,m,n,exact))
    assert stop and c in range(1,5) and n>0 and m in range(31) and exact in (0,1)
    if op=='screen':source.add(Path('bench/truth.i32'))
    if op in ('truth','teacher','reference'):
        extra+=672000000
        create(f'{stop}-{name}.f32')
        if name.startswith('diff-'):
            extra+=100000000
            create(f'{stop}-{name}.probe')
        if name.startswith('routes-'):
            extra+=5000000
            create(f'{stop}-{name}.routes')
        if op=='truth':create('truth.i32')
        elif Path('bench/truth.i32') not in dest:source.add(Path('bench/truth.i32'))
    if op=='features':
        extra+=80000000
        create(f'{stop}-{name}.taps')
        create(f'{stop}-{name}.mtp')
    if op=='capture':
        extra+=200000000
        create(f'{stop}-{m}.idx')
    if op=='reverse':
        for i in range(c):source.add(Path('bench')/f'{stop}-{c}-{name}.paired.{i+1}.ids')
    if op in ('truth','teacher','reference','screen','features','drafttime','decode','answer','recall','reverse'):
        kind='quality' if op in ('truth','teacher','reference','screen') else (suite+name if op in ('reverse','decode','drafttime') else name)
        for i in range(c):
            p=Path('bench')/(kind+'.'+str(i+1)+'.ids')
            assert stop+p.stat().st_size//4+n+(7 if op in ('truth','teacher','reference','features') else 0)<=1048576
            source.add(p)
    elif op in ('capture','verify','tags'):
        assert m>=c and stop+(n+1)*((m+c-1)//c)<=1048576
    else:raise ValueError(op)
for p in sorted(source):
    raw=p.read_bytes()
    if p.name=='freq64.ids':
        ids=list(map(int,raw.split()))
        assert len(set(ids))==len(ids)==65536 and min(ids)>=0 and max(ids)<262144
    elif p.suffix=='.ids' and p.name!='document.ids':
        assert raw and len(raw)%4==0 and all(0<=a[0]<262144 for a in struct.iter_unpack('<i',raw))
    print(hashlib.sha256(raw).hexdigest(),' '+str(p))
assert shutil.disk_usage('/').free>10*2**30
assert shutil.disk_usage('/srv/dev-bulk').free>5*2**30+extra+50000000
