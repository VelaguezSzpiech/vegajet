#!/usr/bin/env python3
import difflib, hashlib, subprocess, shutil
from pathlib import Path
files=['CMakeLists.txt','core/spec_cascade.cpp','core/spec_cascade.hpp','core/vm_engine.cpp','core/vm_engine.hpp','core/vm_lower_ds41.cpp','core/vm_lower_ds41.hpp','tests/test_ds41_dspark_e2e.cpp','tests/test_ds41_dspark_ultra_v3_cpu.cpp','tests/test_ds41_verify_vs_m1_parity.cpp','tests/test_spec_cascade.cpp']
patch=Path('dfly2_mtp_accept_fix.patch').absolute()
rows=[]
for f in files:
    src=Path('base')/f
    assert src.read_bytes()==(Path('../repo')/f).read_bytes(), f+' changed upstream'
    data=subprocess.run(['git','diff','--no-index','--no-ext-diff','--no-color','--',str(src),str(Path('work')/f)],stdout=subprocess.PIPE)
    assert data.returncode==1
    rows.append(data.stdout.replace(b'a/base/',b'a/').replace(b'b/work/',b'b/'))
    p=Path('check')/f
    p.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,p)
patch.write_bytes(b''.join(rows))
for flags in (['--check'],[]):
    subprocess.run(['git','apply','--whitespace=error',*flags,str(patch)],cwd='check',check=True)
for f in files:
    assert (Path('check')/f).read_bytes()==(Path('work')/f).read_bytes()
    print(hashlib.sha256((Path('base')/f).read_bytes()).hexdigest(),f)
print(len(files),'checked files; byte-identical to built source after git apply')
print(hashlib.sha256(patch.read_bytes()).hexdigest(),patch.name)
