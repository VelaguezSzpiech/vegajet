#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Private CPU build of exact prefix replay. No accelerator, live write or activation."""
from __future__ import annotations

import argparse
import difflib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import compose
from compose import B, sha, require

Z=B/"raw/boot1511"
NATIVE=B/"native"
BASE=B/"raw6g/build/engines/hy41"
PIN="76af233d3572e2ed99360d407fa7a3079a5ab5a5d0e7cd5eb1c1b3531c8daca5"
HEAT="5bac775d4ea0e0e1d6b50076aac35edcf42a9a7a2f3298f698ea427cbfeb5062"
GENERATOR="e78e57ddf55a938f92252a29a3c81f0ada6861b11846db258bbca87cbf796b75"
DISPATCH="03c7471f6d2758e73cb257be17f36d8674487b710ec8900729598ec62887ba84"
FILES={
    "core/hy41_prefix.hpp":"dc2324fbe97d5e349a17f414fea10b50e6ee9174aa7a6c750d16ca24b9208d6f",
    "core/hy41_far.hpp":"33b46e49fed49f38e0715490c9013200c7df1d8d2ee857b39428b53e6eb9ffc8",
    "core/hy41_layout.hpp":"1c4274e467788c48e7a488fa76588115b333f2d63c49184bad6377cf3336d15a",
    "core/hy41_far_step.hpp":"754149c7f3b15e20ffdc6f8f7e49d466f2f5447e3394af9a98cf4150538064ab",
}
ORIGINAL={
    "tools/hy41_engine.cpp":"c3a552b4a76dd11d87f70176c61c6abacffc26c8806bea2e1dabd5bc076b0d76",
    "tools/hy41_engine_rows.inc":"d240d469f18577732602777366224f14d4a5c443e49865c5b085fc13fae4d989",
    "tools/hy41_prompt.cpp":"c4783ff5679b504363a18781f2df12cf2b435a9aee509ef5a320272eb0f94e35",
}
CHECKED={
    "core/heat_frame.hpp":HEAT,
    "core/hy41_serve.hpp":"25baccff25b4bfc853bc454b7139f01a7266ebc768675c31bacd6daa0ded82c5",
    "tools/hy41_engine.cpp":"4198750de3e838436f1f2e7ad2f91d6d2aa002395dff0c77c04d6fe819ccb618",
    "tools/hy41_engine_rows.inc":"a33e481ea8f95b23863935cda04419abca4813c52b3a00128159aae77e98c995",
    "tools/hy41_prompt.cpp":"fbce4b4d23c2e1edb97318cebc35bdb179862885ef5b1d94b2dc73b8943cb86e",
    "tools/hy41_prompt.hpp":"044b3f28108001c123b2d2e6cf64ef48e8297134e225f6ee8726276fd06b2f0f",
    "tools/hy41_determinism.hpp":"10d3def7ae754e74c46eb0f57c69da5ad6ed3f3267f2dbe42297b7f3e5a877cd",
}


def main(out,build):
    from install import install
    require(os.environ.get("HY41_HEAT_AUDIT")=="1","only the pulse parent is eligible")
    require(out.parent==Z and out.resolve()==out and not out.exists() and
            re.fullmatch("replay-[a-z0-9.-]{1,48}",out.name),"new private replay output required")
    inputs={HERE.parent/"compose.py":"7ecfca0d45caa004c5dd34a68e1a9d01906d93aac635d87be902c81cf8129d3e",
            **{NATIVE/p:h for p,h in {**ORIGINAL,**FILES}.items()},
            **{HERE/p:sha(HERE/p) for p in ("install.py","shape.hpp","native.py")}}
    def verify():
        for path,h in inputs.items():
            require(not path.is_symlink() and path.is_file() and sha(path)==h,"wrong identity: "+str(path))
    verify()
    entries=compose.runtime(BASE,PIN)
    out.mkdir(mode=0o700)
    compose.build(SimpleNamespace(profile="baseline",base=BASE,pin=PIN,heat=HEAT,
                  generator=GENERATOR,dispatch=DISPATCH,output=out/"parent",prepare=True))
    ref=out/"parent/source"
    require(sha(out/"parent/staged.sha256")=="0e1f491675dad3eef615c706e20be92d9dec814fe3a71c1f4822fb75757e1a0f"
            and all(sha(ref/p)==h for p,h in {**CHECKED,**FILES}.items()),"unexpected guarded source")
    src=out/"source"
    shutil.copytree(ref,src,symlinks=True)
    names=install(src)
    delta=[]
    for name in sorted(names):
        prior=ref/name
        before=prior.read_text().splitlines(keepends=True) if prior.exists() else []
        after=(src/name).read_text().splitlines(keepends=True)
        require(before!=after and (src/name).resolve()==src/name,"bad delta")
        delta.extend(difflib.unified_diff(before,after,"a/"+name if before else "/dev/null","b/"+name))
    (out/"replay.patch").write_text("".join(delta))
    subprocess.run(["patch","-p1","--fuzz=0","--batch","--dry-run","-R","-i",out/"replay.patch"],cwd=src,check=True)
    tree={name:sha(src/name) for name in sorted(set(FILES)|set(CHECKED)|set(names))}
    summary=dict(schema="hy41.replay.native.1",parent=PIN,source=tree,patch=sha(out/"replay.patch"),
                 tools={p.name:inputs[p] for p in inputs if p.parent==HERE},device_access=False,promoted=False)
    if build:
        subprocess.run(["bash",compose.HY/"compile_host.sh",out/"host"],cwd=src,check=True)
        host=out/"host/hy41_flash"
        require(b"exact reader checkpoint" in host.read_bytes(),"missing replay branch")
        summary["host"]=sha(host)
        summary["runtime"]=compose.stage(out,"baseline",BASE,host,"1")
        got=compose.runtime(out/"baseline/build/engines/hy41",summary["runtime"])
        require(got==dict(entries,hy41_flash=summary["host"]),"unexpected runtime delta")
    verify()
    require(all(sha(src/p)==h for p,h in tree.items()) and compose.runtime(BASE,PIN)==entries,"mutated root")
    subprocess.run(["sha256sum","-c","--quiet",out/"parent/staged.sha256"],cwd=ref,check=True)
    (out/"inputs.sha256").write_text("".join(f"{h}  {p}\n" for p,h in inputs.items()))
    (out/"result.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    print("PASS offline replay",sha(out/"result.json"),summary.get("host","prepare only"))


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--build",action="store_true",help="run only through campaign heavy.sh")
    p.add_argument("out",type=Path)
    a=p.parse_args()
    main(a.out,a.build)
