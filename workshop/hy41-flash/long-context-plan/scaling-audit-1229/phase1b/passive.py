"""Create a non-executable review copy. No installation or GPU access."""
from pathlib import Path
import hashlib,shutil,subprocess
root=Path(__file__).absolute().parent
origin=root.parents[1]/'cert-1229-1229/slots/serve/full/fast/passive-1/A4'
out=root/'passive'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(p):
    subprocess.run(['sha256sum','-c','--quiet',p.name],cwd=p.parent,check=True)
def write(p,data):
    p.chmod(0o600)
    p.write_bytes(data)
    p.chmod(0o400)
def update(p):
    rows=[]
    for row in p.read_text().splitlines():
        _,name=row.split('  ',1)
        rows.append(sha(p.parent/name)+'  '+name+'\n')
    write(p,''.join(rows).encode())
    verify(p)
assert sha(origin/'live.sha256')=='61782ab93c110cbf6c65d2df295a0158c47d7d9721b9fe8d1379f61a0e1b4e77'
verify(origin/'live.sha256')
assert (root/'cpu/result.txt').read_text().splitlines()[-1].startswith('PASS CPU metadata only')
shutil.copytree(origin,out)
engine=out/'build/engines/hy41'
new=sha(root/'build/hy41_flash')
old=(out/'COMMIT').read_text().strip()
assert old==sha(engine/'hy41_flash')
write(engine/'hy41_flash',(root/'build/hy41_flash').read_bytes())
write(out/'COMMIT',(new+'\n').encode())
launcher=(out/'vegajet-run').read_text()
assert launcher.count(old)==1
launcher=launcher.replace(old,new).replace('a.slot_width not in (2,4)','a.slot_width != 4')
compile(launcher,'vegajet-run','exec')
write(out/'vegajet-run',launcher.encode())
p=out/'server.py'
server=p.read_text()
needle='    if (not telemetry.clean(current) or'
assert server.count(needle)==1
server=server.replace(needle,'''    if any(c['mclk'] != 1140 or c['watts'] != 175.0 for c in current['cards']):
        raise RuntimeError('phase one requires 1140 MHz and a 175 W cap on every card')
'''+needle)
compile(server,'server.py','exec')
write(p,server.encode())
for p in (out/"server.py",out/"vegajet-run",engine/"independent.py",engine/"hy41_serve.py"):
    x=p.read_text().replace("'q8' if a.ctx <= 262144 else CACHE","CACHE").replace("262144","247552").replace("258048","247528").replace("CONTEXT - 4096","CONTEXT - max(24,budget)").replace("stock Q8","stock Q5").replace("247552 Q8","247552 Q5").replace("native Q8","native Q5").replace("raw Q8","raw Q5")
    compile(x,str(p),"exec")
    write(p,x.encode())
update(engine/'runtime.sha256')
update(out/'live.sha256')
print('PASS sealed CPU review copy only',sha(out/'live.sha256'))
