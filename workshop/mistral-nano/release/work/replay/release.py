from pathlib import Path
import os, shutil, subprocess as sp, sys, hashlib
def run(*a, cwd=None, **kw): sp.run(a, cwd=cwd,check=True,**kw)
def change(p,a,b):
 s=p.read_text(); assert s.count(a)==1,(p,a)
 p.write_text(s.replace(a,b))
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
for key in sys.argv[1:]:
 name,old,src,bins={'q':('qwen4','8b0dc9d6-swarm-ablit','q',['vj_q4_serve','vj_q4_engine']), 'h':('hy41','bab54646','h',['hy41_flash']), 'd':('ds41','08c4a71e','d',['vegajet'])}[key]
 base=Path('/srv/dev/opt/vegajet-'+name) if key!='d' else Path('/srv/dev-bulk/vj-ds41-swarm/live_ds41')
 orig=base/old
 run('sha256sum','-c','--quiet','live.sha256',cwd=orig)
 new=base/(old+'-thermal')
 assert not new.exists()
 shutil.copytree(orig,new,symlinks=True)
 for f in bins:
  source=Path(key+'b')/f
  assert b'HBM_PAUSE' in source.read_bytes(),source
  shutil.copy2(source,new/f)
 run('tar','-czf',str(new/'source.tgz'),'-C',src,'.')
 if key=='q':
  change(new/'README.md','The engine pauses at 82 C junction or 69 C memory and goes on below 70 and 62 (`HeatGuard`).','The host engine reads /etc/workstation/llm-thermal.conf at startup. Defaults pause at 88 C junction or 71 C HBM and resume at or below 78 and 64 respectively.')
 elif key=='h':
  change(new/'README.md','pauses at 79 or 70, the guard ends it at 81 or 72.', 'reads /etc/workstation/llm-thermal.conf at startup and pauses at 80 C junction or 71 C HBM by default. Both readings must reach 78 and 64 C or below before resuming. The local 81/72 C stop takes precedence, so junction pause is capped at 80 C.')
  change(new/'serve.sh','pauses at 79 or 70','uses shared thermal limits capped at 80 or 71')
 else:
  change(new/'switches.sh',str(orig/'raw_ls.env'),str(new/'raw_ls.env'))
  with (new/'switches.sh').open('a') as f:f.write('\nexport VJ_LLM_THERMAL=1\n')
  (new/'README.md').write_text('DeepSeek 08c4a71e with host thermal changes. Prefill and single-slot decode use /etc/workstation/llm-thermal.conf. The independent 82/72 C stop caps the junction pause at 81 C. Default HBM pause is 71 C. Both sensors must reach 78/64 C or below to resume. The existing prefill controller still targets 76 C junction.\n')
 with (new/'README.md').open('a') as f:f.write('\nThis thermal release includes host changes in source.tgz. The original host and identical GPU kernels remain in ../'+old+'. CPU tests only.\n')
 manifest=new/'live.sha256'
 rows=[]
 for line in manifest.read_text().splitlines():
  digest,f=line.split('  ',1)
  if (new/f).name not in bins+['source.tgz','serve.sh','README.md','switches.sh']: assert sha(new/f)==digest, f
  rows.append(sha(new/f)+'  '+f)
 manifest.write_text('\n'.join(rows)+'\n')
 run('sha256sum','-c','--quiet','live.sha256',cwd=new)
 launcher='vegajet-'+name
 if key!='d':
  run(str(new/launcher),'--dry-run',env={**os.environ,'VEGAJET_'+name.upper()+'_DIR':str(new)})
  assert os.readlink(base/'current')==old
  (base/'current.thermal').symlink_to(new.name)
  os.replace(base/'current.thermal',base/'current')
 else:
  active=Path.home()/'.local/bin'/launcher
  assert active.read_bytes()==(base/launcher).read_bytes()
  newscript=active.with_name(launcher+'.thermal')
  shutil.copy2(active,newscript)
  change(newscript,str(orig),str(new))
  run(str(newscript),'--dry-run')
  os.replace(newscript,active)
 run(str(Path.home()/'.local/bin'/launcher),'--dry-run')
 print(name, 'live', new,flush=True)
