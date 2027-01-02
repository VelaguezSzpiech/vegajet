import os,signal,select,pathlib,json,subprocess
root=pathlib.Path('$HOME/local-ai')
try:
 fd=os.pidfd_open(64723)
except ProcessLookupError:
 fd=None
if fd is not None:
 ready=select.select([fd],[],[],450)[0]
 os.close(fd)
 if not ready: raise SystemExit('Current arm did not finish; old loop remains paused')
v=json.loads((root/'results/runs/20261111T2132Z-203a98-opt-swizzle/verdict.json').read_text())
names=subprocess.run(['sudo','-n','docker','ps','--format','{{.Names}}'],check=True,capture_output=True,text=True).stdout.splitlines()
assert 'strata-trial-203a98' not in names, 'Trial container remains; old loop stays paused'
cmd=pathlib.Path('/proc/63213/cmdline').read_bytes().replace(b'\0',b' ').decode().strip()
assert cmd=='bash $HOME/local-ai/results/tuning-203a98/run-options-direct.sh',cmd
os.kill(63213,signal.SIGKILL)
subprocess.run(['python3','scripts/bench_record.py','result','--id','20261111T2132Z-203a98-opt-swizzle','--verdict',str(v.get('outcome'))+': '+str(v.get('reason'))+'; smoke only, not promoted','--correctness','See trial verdict.json'],cwd=root,check=True)
assert not any((root/'run'/n).exists() for n in ('TRIPPED','NO-GPU-STOP')), 'Safety latch prevents continuation'
assert not str(v.get('reason') or '').startswith('cleanup failed'), 'Cleanup failure prevents continuation'
os.chdir(root)
os.execvp('bash',['bash',str(root/'results/tuning-203a98/run-options-direct2.sh')])
