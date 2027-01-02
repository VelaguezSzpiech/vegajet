#!/usr/bin/env python3
import os,sys,subprocess as sp
from pathlib import Path
w=Path(__file__).resolve().parent; root=w.parents[1];sys.path.insert(0,str(w.parent/'src/tests/hy41_sprint')); import deep
b=Path(os.environ['DEV_BULK'])/'builds/hy41/s1227b/spd';o=b/sys.argv[1]; live=b/sys.argv[2];tag=sys.argv[3]
cmd=deep.command(root,live,b/'deep',True,len(sys.argv)>4)
env=dict(os.environ,VJ_HY41_RAM_MAP='1',VJ_HY41_EARLY_CHECK='1',VJ_HY41_PATCH_CHECK='1',LAUNCH_LOG=str(o/'tmp'/tag),SLIDE_K='66',CWSR='20930560',MODINDEX=str(o/'index_all.txt'),VJ_VA_SLIDE='1',VJ_ALLOW_GPU='1',TMPDIR=str(o/'tmp'))
for arg in cmd[3:cmd.index(live/'hy41_flash')]:
 k,v=arg.split('=',1)
 if k.startswith('VJ_'):env[k]=v
with (w/(tag+'.log')).open('x') as out:
 sp.run(['timeout','200',o/'replay_all',*cmd[cmd.index(live/'hy41_flash')+1:]],env=env,stdout=out,stderr=sp.STDOUT,check=True)
print(deep.outputs(w/(tag+'.log'))[1])
