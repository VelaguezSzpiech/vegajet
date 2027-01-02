# SPDX-License-Identifier: AGPL-3.0-only
"""Run from a build directory with the original D02 audit directory as argument."""
from pathlib import Path
from hashlib import sha256
import os
import re
import subprocess as sp
import sys

if not __debug__:
    raise SystemExit('assertions required')
audit = Path(sys.argv[1])
work = Path('rollback')
work.mkdir()
os.environ['TMPDIR'] = str(work.resolve())
patch = Path('candidate.patch').read_bytes()
assert patch == (audit/'candidate.patch').read_bytes()
files = re.findall(r'^diff --git a/(\S+) b/\1$', patch.decode(), re.M)
assert len(files)==11 and sha256(patch).hexdigest()=='fa99f65f45c01f41229f38a694c2c47ad62eafe6dcd2c06319007d7d96d87f2c'
for name in files:
    data = (Path('src')/name).read_bytes()
    assert data == (audit/'src'/name).read_bytes()
    path = work/name
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(data)
sp.run(['patch','--batch','--reverse','--fuzz=0','-p1'],input=patch,cwd=work,check=True)
for name in files:
    base, restored = Path('stock')/name,work/name
    if base.exists():
        assert base.read_bytes()==restored.read_bytes()
    else:
        assert not restored.exists()
assert Path('host/restored.cpp').read_bytes()==Path('src/tools/hy41_engine.cpp').read_bytes()==(audit/'src/tools/hy41_engine.cpp').read_bytes()
print('PASS audit matches D02, 11-file rollback and heated host restored')

# Compile the actual base-module selector, not a second implementation of it.
host=Path('host/hy41_engine.cpp').read_text()
fragment = host[host.index('        std::vector<const char*> base_mods'):host.index('        for (const char* m : base_mods)')]
assert fragment.count('d02/vj_hy41_d02')==1
source = '''#include <cstdlib>
#include <cstring>
#include <vector>
#include <cstdio>
int main(int argc,char**) {
 bool far_ctx=argc==2, striped_ctx=false;
''' + fragment + '''
 for (auto m:base_mods) puts(m);
}
'''
(work/'selector.cpp').write_text(source)
sp.run(['g++','-std=c++20','selector.cpp','-o','selector'],cwd=work,check=True)
for val in (None,'','0','true','01','1 ','1'):
    env=os.environ.copy()
    env.pop('VJ_HY41_SCREEN_ROWS',None)
    if val is not None:
        env['VJ_HY41_SCREEN_ROWS']=val
    for far in (False,True):
        result=sp.check_output(['./selector']+(['far'] if far else []),cwd=work,env=env,text=True).splitlines()
        assert result==['vj_kfd_base','vj_hy41_step']+(['d02/vj_hy41_d02'] if far and val=='1' else [])
print('PASS extracted loader selection: 14 cases; no loader or engine executed')
