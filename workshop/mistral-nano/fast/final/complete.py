"""Only publish the closeout record after proofs and a local documentation commit."""
import hashlib,json,os,subprocess
from pathlib import Path
w=Path(__file__).absolute().parent;b=w.parent
p=Path('/srv/dev/projects/m5n-fast')
def sha(f):
 with f.open('rb') as src:return hashlib.file_digest(src,'sha256').hexdigest()
def git(*args):return subprocess.check_output(['git','-C',str(p),*args])
head=git('rev-parse','HEAD').decode().strip()
assert git('status','--porcelain','-uno')==b''
for filename in ('SWARM.md','FAST_RESULTS.md'):
 assert git('show',f'HEAD:tools/m5n/{filename}')==(w/'FAST_RESULTS.md' if filename.startswith('FAST') else b.parent/filename).read_bytes()
assert (w/'proof/final-audit.md').read_text().strip().endswith('VERDICT: PASS')
q=json.loads((w/'proof/final-queue.json').read_text())
assert q['commit']==head and not q['tracked_diff']
assert q['queue']=={'mode':'managed','jobs':[],'queue_clear_cards':[0,1,2]}
assert not (q['TRIPPED'] or q['ue'] or q['de'] or q['owned_workers'] or q['nano_servers'] or q['listening'] or sum(q['swap_kib']))
assert q['hashes']==1737 and '1737/1737'in(w/'proof/final-protected.log').read_text()
assert (w/'proof/outcomes.log').read_text().count('PASS ')==6
assert len((b/'HANDOFF.md').read_text().split())<600
assert 'pending' not in (b/'HANDOFF.md').read_text().lower()
subprocess.run(['sha256sum','-c','--quiet','approved.sha256'],check=True,cwd=w)
paths=[b/f for f in ('HANDOFF.md','REQUIREMENTS.md','LEARNED.tsv','WAVES.md','PROTECTED.sha256','path-a/TTA.md','path-b/MEASURED.md','path-c/MEASURED.md','swarm4/Scoreboard.md','swarm4/promotion.json','spec5/Scoreboard.md','spec5/decision.json')]
paths+=[b.parent/'SWARM.md', w/'FAST_RESULTS.md', w/'legacy/runs/guardedt4/report.json',w/'approved.sha256']
paths+=sorted(f for f in (w/'proof').rglob('*') if f.is_file()and not f.is_symlink() and f.name!='lock')
paths+=sorted(f for f in (w/'logs').rglob('*') if f.is_file()and not f.is_symlink())
receipt=w/'evidence.sha256'
receipt.write_text(''.join(f'{sha(f)}  {os.path.relpath(f,w)}\n'for f in paths))
subprocess.run(['sha256sum','--quiet','-c','evidence.sha256'],check=True,cwd=w)
intro=f"""# Local Nano closeout at {q['utc']}

All five final checks have evidence. Speed, flatness, adapter overhead, cache and promotion misses are explicit below. The owner closed the bounded phases and training has ended. No changes were pushed.

1. Installed Pi and health data are in final/proof/*-report.json and final/proof/*-health.json. The installed Q8 service completed two capped 256-token turns each at 1×1M, 2×1M and 4×250K and recalled 21/21, plus growth 3/3.
2. final/proof/outcomes.log, fast*-delegate.log, fast-turbo-tool*.log, shells.log and acp.log cover status, runs of 1, 2 and 4, the installed Pi tool and both agy profiles.
3. final/proof/final-protected.log and final/legacy/runs/guardedt4/report.json cover 1,737/1,737 and live 8/9/10. After installation, legacy-installed.log and pi-tool-golden.log each verified ten answers.
4. final/proof/final-audit.md ends in VERDICT: PASS. Local commit {head}. The operating guide and the morning/experiment ledgers are current. final/proof/final-queue.json reports managed mode, no jobs, all three clear, no owned workers or Nano listeners, zero UE/DE and zero swap.
5. The final goal and rate tables follow. For the evidence index, run the standard SHA-256 manifest check on evidence.sha256 in final/. The manifest covers {len(paths)} files and its own SHA-256 is {sha(receipt)}.

"""
assert not (b/'DONE').exists()
with (b/'DONE').open('x') as out:out.write(intro+(w/'FAST_RESULTS.md').read_text())
print('Section 9 evidence complete',head, len(paths),'digests verified',b/'DONE')
