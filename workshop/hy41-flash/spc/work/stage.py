import hashlib,shutil,json,pathlib,subprocess,sys
P=pathlib.Path
base=P('/srv/dev/opt/vegajet-hy41/current')
b=P('/srv/dev-bulk/builds/hy41/s1227b/spc')
name,rev,module=sys.argv[1:4]; out=b/name
assert name.startswith('C-') and '/' not in name and not out.exists()
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert (base/'COMMIT').read_text().strip().startswith('8c872fe2')
shutil.copytree(base,out,ignore=shutil.ignore_patterns('source.tgz','live.sha256','COMMIT','SHA256SUMS','__pycache__'))
commit=subprocess.check_output(['git','rev-parse',rev],text=True).strip()
(out/'COMMIT').write_text(commit+'\n')
if len(sys.argv)>4:
 shutil.copy2(b/sys.argv[4],out/'hy41_flash')
 if name=='C-trace-02':
  py=out/'hy41_serve.py'; s=py.read_text(); assert s.count("env = {**os.environ,")==1
  py.write_text(s.replace("env = {**os.environ,","env = {**os.environ, 'HY41_PRE_INTERVALS': '1',"))
 if module=='planmod':
  py=out/'hy41_serve.py'; s=py.read_text(); assert s.count("'--prompt-way', '26'")==1
  py.write_text(s.replace("'--prompt-way', '26'","'--prompt-way', '31', '--prompt-rows', '128'"))
for d in (out/'mod',out/'pmod'):
 for f in (b/module).glob('*.hsaco'):
  if (d/f.name).exists() or d.name=='pmod':shutil.copy2(f,d/f.name)
 (d/'SHA256SUMS').write_text(''.join(f'{sha(f)} {f.stat().st_size} {f.name}\n' for f in sorted(d.glob('*.hsaco'))))
files=sorted(p for p in out.rglob('*') if p.is_file()); (out/'live.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(out)}\n' for p in files))
subprocess.run(['sha256sum','-c','--quiet','live.sha256'],cwd=out,check=True)
(b/(name+'.json')).write_text(json.dumps(dict(name=name,case='needle8',live=str(out),sha256=sha(out/'live.sha256'),engine=sha(out/'hy41_flash'),commit=commit),indent=2)+'\n')
