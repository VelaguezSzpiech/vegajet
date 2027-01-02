import json,shutil
from pathlib import Path
w=Path(__file__).resolve().parent;r=w.parent;d=r/'src/proofs/astra2-round3-cpu';d.mkdir(parents=True,exist_ok=True)
sets=[('Score batch',w/'batchscore/summary.json',9),('One-head merge',w/'batchscore/single-summary.json',10),('Narrow heads',w/'narrowheads/summary.json',10)]
lines=['# Round3 CPU experiment record','','Production integration build remains d6cc546e (hill2). These prototypes are not enabled in the model runtime and have no accepted speed proof or card eligibility.','', 'All times below are SIMULATED with simulator09048da7610f. Exact comparisons use captured layer38 model data, independent old-attention reference, status/counter/NaN checks. Only tested shapes are covered.','']
complete=True
for title,f,n in sets:
 a=json.loads(f.read_text()) if f.exists() else [];complete &= len(a)==n
 lines += [f'## {title}', '',f'{len(a)}/{n} checks complete; {sum(x["bits"] for x in a)} exact.', '', '| Rows | Variant | us/launch | Exact |','|---:|---|---:|---|']
 for x in a:
  variant=str(x['batch']) if 'batch' in x else f'{x["layout"]}, H{x["heads"]}'
  lines.append(f'| {x["rows"]} | {variant} | {x["us"]} | {x["bits"]} |')
 lines+=['']
 if f.exists():shutil.copy2(f,d/(f.parent.name+'-'+f.name))
lines+=['## Gates and interpretation','','Manifest and strict ISA gates and instruction-hazard checks pass all8 modules. Maximum63VGPR,0spills,23,900B text. Narrow H2/H3 modules45..53VGPR. The 240-shape layout/counter coverage enumeration passes.','','Batch-only tiny three-row changes are not stable: independent baselines differ by0.105us. Large five-/six-row regressions arise when smaller batches take the continuation path. One-head merging adds barriers. Narrow-head groups duplicate more decode/reduction work. No new hardware speedup or production promotion is claimed.','','The zero-delta ram-prove was DISPROVED (0gain <=30.6us/token error). It is retained as a rejected consistency check, NOT a card proof. No claim was raised. CPU experimentation follows the owner CLIMB instruction permitting an inner loop without a minimum gain.','','See the design notes and source snapshots in this folder. Builds use hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I REPO_ROOT, followed by clang-offload-bundler --unbundle. No binaries are committed.','','Complete: '+str(complete)+'.']
(d/'REPORT.md').write_text('\n'.join(lines)+'\n')
for sub in ('batchscore','narrowheads'):
 out=d/sub;out.mkdir(exist_ok=True)
 for p in (w/sub).iterdir():
  if p.suffix in ('.hip',) or p.name in ('DESIGN.md','strict-gate.log','single-strict.log','check_layout.py','check_layout.json','residency.json','replay-bound.json','trace-shapes.json','prove.json') or p.name.endswith('.hazard.log'):
   shutil.copy2(p,out/p.name)
shutil.copy2(w/'round3-artifacts.json',d/'artifacts.json')
print({'complete':complete,'report':str(d/'REPORT.md')})
