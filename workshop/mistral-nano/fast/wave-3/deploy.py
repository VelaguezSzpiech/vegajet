"""Install both profiles and shared clients as one backed-up transaction."""
import os,sys,stat,subprocess,tempfile,shutil,json,hashlib,time
from pathlib import Path
w=Path(__file__).resolve().parent
b=w.parent
m=b.parent
i=b/'integration/tools/m5n'
h=Path('$HOME')
r=m/'release/src/tools/m5n'
prod=b/'production'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
def check(cmd,**kwargs):
    subprocess.run(list(map(str,cmd)),check=True,**kwargs)
def protect(label):check(['bash',b/'protect',label])
def plan():
    for item in json.loads((b/'integration/docs/plan.json').read_text()):
        path=Path(item['target'])
        assert sha(path)==item['before'],('changed since staging',path)
        yield path,Path(item['source']),None
    # Dereference only when reading. Replace the old link itself on install.
    for src,dst in [('nano_delegate.py','nano-delegate'),*[(n,n) for n in ('pi-swarm','pi-nano','nano-swarm.ts','nano-budget.js')]]:
        path=m/dst
        assert sha(path)==sha(r/src),path
        yield path,i/src,0o755 if dst in ('nano-delegate','pi-swarm','pi-nano') else 0o644
    for home in (h,h/'.agui/agui1/home',h/'.agui/agui2/home'):
        assert (home/'.pi').is_dir()
        for name in ('nano-fast','nano-fast-turbo'):
            path=home/'.pi'/name/'settings.json'
            assert not path.parent.is_symlink() and (not path.exists() or sha(path)==sha(i/'nano-fast-settings.json'))
            yield path,i/'nano-fast-settings.json',0o600
def state(p):
    if p.is_symlink():return ('link',os.readlink(p),sha(p))
    if p.exists():
        assert p.is_file()
        return ('file',p.stat().st_mode & 0o777,sha(p))
    return ('absent',None,None)
def swap(path,source,mode):
    path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.nano-fast-',dir=path.parent) as temp:
        t=Path(temp)/path.name
        if mode=='link': t.symlink_to(source)
        else:
            shutil.copyfile(source,t)
            t.chmod(mode)
        os.replace(t,path)
def passfile(p):
    return p.read_text().strip().splitlines()[-1].strip().strip('*')=='VERDICT: PASS'
def apply():
    if not __debug__: raise RuntimeError("Run deploy.py without -O so preconditions and review gates are active")
    protected={line[66:] for line in (b/'PROTECTED.sha256').read_text().splitlines()}
    assert len(protected)==1737
    targets=list(plan())
    assert len(set(p for p,_,_ in targets))==len(targets)
    targets.extend((h/'.local/bin'/n,prod/'nano-fast','link') for n in ('nano-fast','nano-fast-turbo'))
    assert not prod.exists() and not prod.is_symlink()
    for path,src,mode in targets:
        assert str(path) not in protected and str(path.resolve()) not in protected
        if mode=='link':assert state(path)[0]=='absent'
        else: assert src.is_file()
    for sub in ('','q8','turbo'):check(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=w/'install'/sub)
    print('Checked',len(targets),'isolated targets,',len(protected),'protected files',flush=True)
    if sys.argv[1:]!=['--install']:return
    reg=w/'legacy/runs/protected3254e2a4/report.json'
    j=json.loads(reg.read_text())
    assert j['verdict']=='PASS' and set(j['results'])=={'batches','slot_isolation','failures','lease','status'}
    assert all(v['ok'] for v in j['results'].values())
    check(['sha256sum','-c','--quiet',w/'logs/live-clients.sha256'])
    for p in (b/'audit-int8/AUDIT.md',b/'agents/admitfinal/RESULT.md',b/'agents/wiringcheck/RESULT.md',w/'proof/review.md'):
        assert passfile(p),p
    for a in ('turbo','fast'):
        assert json.loads((b/f'wave-2/{a}.gate.json').read_text())['correct'] is True
    protect('before Wave 3 install')
    backup=b/'backups'/time.strftime('w3-%Y%m%d-%H%M%S',time.gmtime())
    backup.mkdir(mode=0o700,parents=True,exist_ok=False)
    existing={}
    for path,src,mode in targets:
        kind,value,digest=state(path)
        key=str(path)
        existing[key]=[kind,value,digest]
        if kind!='absent':
            old=backup/key[1:]
            old.parent.mkdir(parents=True,exist_ok=True)
            if kind=='link':
                old.symlink_to(value)
                shutil.copyfile(path,old.with_name(old.name+'.contents'))
            else:shutil.copy2(path,old)
            assert sha(old)==digest
    (backup/'backup.json').write_text(json.dumps(existing,indent=2))
    image=backup/'pending'
    shutil.copytree(w/'install',image)
    for sub in ('','q8','turbo'):check(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=image/sub)
    assert not prod.exists()
    os.rename(image,prod)
    print('Backups',backup,flush=True)
    changed=[]
    try:
        for path,src,mode in targets:
            kind,value,digest=state(path)
            assert existing[str(path)]==[kind,value,digest],('changed during install',path)
            swap(path,src,mode or (value if kind=='file' else 0o644))
            changed.append(path)
            assert sha(path)==sha(src)
            print('Installed',path,sha(path))
        protect('after Wave 3 install')
    except BaseException:
        for path in reversed(changed):
            kind,val,dig=existing[str(path)]
            if kind=='absent':path.unlink()
            elif kind=='link':swap(path,val,'link')
            else:swap(path,backup/str(path)[1:],val)
            assert sha(path)==dig
        os.rename(prod,backup/'uninstalled')
        protect('Wave 3 rolled back')
        raise
    (w/'proof/installed.json').write_text(json.dumps({str(p):sha(p) for p in changed},indent=2))
if __name__=='__main__':apply()
