from pathlib import Path
import json,shutil,hashlib,datetime
r=Path(__file__).resolve().parents[1];w=r/'work/downlook';d=r/'src/proofs/astra2-round4-cpu'
sets=[('Lookup depth','summary.json',9),('Compact table','compact-summary.json',9),('Static width','static-summary.json',6)]
lines=['# Round4 Down CPU results','','Simulator: d6476e8ccf61, copied unchanged from the approved shared simulator after its01:58 publication. Earlier09048 timings are obsolete and retained only under work/downlook/obsolete-09048. No card eligibility or whole-step speedup is claimed.','', 'The upstream down_toks baseline rebuild is byte-identical to m20dt. Full outputs are compared with down_m6 and down_rows on captured layer4 data and p10/median/p90 route shapes. No runtime dispatch enabled.','']
allrows=[]
for title,file,count in sets:
 rows=json.loads((w/file).read_text()) if (w/file).exists() else [];assert all(x['bits'] and x['rc']==0 for x in rows),(file,rows)
 allrows+=rows;lines+=['## '+title+f' ({len(rows)}/{count} current-version cases complete)','','| Rows / route | Variant | SIMULATED us | Bits |','|---|---|---:|---|']
 for x in rows:lines.append(f"|{x['rows']} / {x['tag']}|{x['ahead']}|{x['us']:.3f}|exact|")
 lines+=['']
lines+=['## Gates and interpretation','','Twelve modules built including baseline. Three rejected for spills before simulation: dynamic depths4/5 (3/5 spilled registers,16/24B scratch), static3 depth5 (2 spills,12B scratch). Nine surviving modules pass the local manifest, tiled64-VGPR strict gate and instruction hazards;0spills. Compact depths1/3 use48/58VGPR and24KiB LDS; static width2/3 depth4 uses63/64VGPR. The compact-table CPU enumeration verifies all32768 coefficients and reduction bounds for rows1–6.','',f'Completed {len(allrows)} of24 scheduled exact simulator cases. Remaining cases are NOT validated on the current version; stopped at a checkpoint during a long shared model job after the completed hardware diagnostic. See RESUME.md. Times are per kernel launch, not full-step gains. The card result of this round is a separate identical-one-row control diagnostic (proofs/hill-p8-r3/ROUND4-control.md). hill2 remains rejected; no acceptance limit changed.','','Reproduction: restore the snapshot files into lane work/downlook, keep the relative include tree, use build.py/compact_build.py/static_build.py and the three sweep scripts. The harness is the immutable clrace3 c18 card_probe; real fixtures remain read-only in clunlock/work/opus/fix. All builds and simulations ran on CPU; control1 uses the immutable hill2 model binary.','']
(d/'REPORT.md').write_text('\n'.join(lines))
for p in w.iterdir():
 if p.is_file() and p.name!='remaining.py' and (p.suffix in ('.hip','.py') or p.name in ['DESIGN.md','RESUME.md','artifacts.json','header-hashes.json','check-compact.json','strict.log','compact-strict.log','summary.json','compact-summary.json','static-summary.json','static-build.json']):shutil.copy2(p,d/p.name)
for name in ['a1','a2','a3','compact1','compact3','static2a3','static2a4','static3a3','static3a4']:
 for sub in ['build.log','hazard.log']:
  if (w/name/sub).exists():shutil.copy2(w/name/sub,d/(name+'-'+sub))
art=[]
for p in w.glob('*/vj_ds41_iq1m_down_toks_f32_iq1s.hsaco'):
 art.append({'variant':p.parent.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
(d/'all-module-hashes.json').write_text(json.dumps(art,indent=2)+'\n')
print('PASS',len(allrows),'exact cases; report',d/'REPORT.md')
