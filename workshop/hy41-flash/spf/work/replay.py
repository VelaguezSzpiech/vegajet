import os,sys,subprocess as sp
from pathlib import Path
sys.path.insert(0,'tests/hy41_sprint')
import deep
z=Path(sys.argv[1]); d=z.parents[1]/'spd'; live=d/'live-candidate'
cmd=deep.command(Path.cwd().parents[1],live,d/'deep',True,True)
env=dict(os.environ,VJ_HY41_RAM_MAP='1',VJ_HY41_EARLY_CHECK='1',VJ_HY41_PATCH_CHECK='1',LAUNCH_LOG=str(z/'launch'),SLIDE_K='66',CWSR='20930560',MODINDEX=str(z/'index_all.txt'),VJ_VA_SLIDE='1',VJ_ALLOW_GPU='1',VJ_HY41_SCREEN_ROWS=os.environ.get('VJ_HY41_SCREEN_ROWS','1'))
for arg in cmd[3:cmd.index(live/'hy41_flash')]:
    k,v=arg.split('=',1)
    if k.startswith('VJ_'):env[k]=v
args=cmd[cmd.index(live/'hy41_flash')+1:]; args[args.index('--mod')+1]=z/'mod'
if os.getenv('COPY_TEST'):
    args=[a.replace(':16:',':96:') if isinstance(a,str) and a.startswith('sw-at-') else a for a in args]
with (z/'replay.log').open('w') as out:
    sp.run(['timeout','200',z/'replay_all',*args],env=env,stdout=out,stderr=sp.STDOUT,check=True)
print('CPU launch smoke only',deep.outputs(z/'replay.log')[1])
