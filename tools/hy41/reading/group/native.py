#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Build a private, unsealed R02 runtime. Never start, publish or stage a server."""
import argparse
import hashlib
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
BASE=B/"raw6g/build/engines/hy41"
PIN="76af233d3572e2ed99360d407fa7a3079a5ab5a5d0e7cd5eb1c1b3531c8daca5"
HEAT="5bac775d4ea0e0e1d6b50076aac35edcf42a9a7a2f3298f698ea427cbfeb5062"
GENERATOR="e78e57ddf55a938f92252a29a3c81f0ada6861b11846db258bbca87cbf796b75"
DISPATCH="03c7471f6d2758e73cb257be17f36d8674487b710ec8900729598ec62887ba84"
OBJECT="a73ba2e861ec9d774d1eb39d513094656f60e8ea7d78da2c091059120cbdfd69"
STOCK="f1d87faa6d8bb545b7e8a584e81e980a515a4807d9acd036d959fb4243a27b8d"
ADDON="pmod/vj_hy41_prefill_r02.hsaco"
MANIFEST="pmod/SHA256SUMS"
FILES={
    "tools/hy41_prompt.cpp":"fbce4b4d23c2e1edb97318cebc35bdb179862885ef5b1d94b2dc73b8943cb86e",
    "core/kfd_runtime.cpp":"be591dd0f4a3d0fc2bf7c92b7455db2d05924ad6dcfb959138d99a80e741a3a2",
    "core/kfd_device.hpp":"9d05ea1999bfae1dc5eb53b4c00748aed1574183f99eac1d53db7167dc933748",
    "core/hy41_prefill.hpp":"91caef55060f5ea4d9fa4ce908c3b079faa44e588256c3259291cf99f31e986a",
    "core/heat_frame.hpp":HEAT,
}
HELPERS={
    HERE/"install.hpp":"d61e31b72be4f68e490a15849578096af35732a1337c16a0481787cd6eb48812",
    HERE/"paired.hiph":"a50c9d01f10b1e3b70570ba74492f14d9bdf8ce2be64c78f1c721c69bf2b11d9",
    HERE/"module.hip":"7126065bf0dbea4102380e8e7bc921dbc915e74552068ed625c6cc7d0ac1cfbc",
    HERE.parent/"compose.py":"7ecfca0d45caa004c5dd34a68e1a9d01906d93aac635d87be902c81cf8129d3e",
}


def source(out):
    require(os.environ.get("HY41_HEAT_AUDIT")=="1","only the pulse parent is eligible")
    compose.build(SimpleNamespace(profile="baseline",base=BASE,pin=PIN,heat=HEAT,
                  generator=GENERATOR,dispatch=DISPATCH,output=out/"parent",prepare=True))
    ref=out/"parent/source"
    require(sha(out/"parent/staged.sha256")=="0e1f491675dad3eef615c706e20be92d9dec814fe3a71c1f4822fb75757e1a0f",
            "changed bootstrap")
    require(all(sha(ref/name)==h for name,h in FILES.items()),"unreviewed raw6g source")
    src=out/"source"
    shutil.copytree(ref,src,symlinks=True)
    target=src/"tools/hy41_prompt.cpp"
    before=target.read_text()
    anchor='#include "core/kfd_device.hpp"\n'
    entry="    for (uint32_t c = 0; c < kCards; ++c) for (const char* m : mods)"
    lines=[line for line in before.splitlines(keepends=True) if line.startswith(entry)]
    require(len(lines)==1 and "p.h.dev->load_hsaco(" in lines[0] and before.count(anchor)==1,
            "wrong kernel registration site")
    code="""    static_assert(sizeof(pre::ExpertKA)==80 && kCards==3);
    for (uint32_t c=0;c<kCards;++c) {
        std::string err;
        if (!r02::install(*p.h.dev,c,p.h.mod,way,rows,err)) p.stop("R02 load: "+err);
    }
    if (std::printf("HY41R02 registered 2 IQ4_XS T2 kernels on 3 ranks, executable image %u bytes/rank\\n",
                    r02::kImageBytes)<0 || std::fflush(stdout)) p.stop("R02 load receipt");
"""
    include='#include "tools/hy41_r02.hpp"\n'
    after=before.replace(anchor,anchor+include).replace(lines[0],lines[0]+code)
    require(after.replace(include,"").replace(code,"")==before,"unrelated change in prompt reader")
    target.write_text(after)
    shutil.copyfile(HERE/"install.hpp",src/"tools/hy41_r02.hpp")
    return src


def stage(out,object_path,host,entries):
    expected=entries.copy()
    require(entries["pmod/vj_hy41_prefill_expert.hsaco"]==STOCK and
            entries[MANIFEST]=="7ff6ddc89edc075954e2894af6dd49a7d9bb7bcd734ee90148082810829ecec5"
            and ADDON not in entries and sha(object_path)==OBJECT,"module mismatch")
    pmod=(BASE/MANIFEST).read_text()
    require(pmod.endswith("\n") and Path(ADDON).name not in pmod,"unexpected module manifest")
    pmod+=f"{OBJECT} {object_path.stat().st_size} {Path(ADDON).name}\n"
    expected[MANIFEST]=hashlib.sha256(pmod.encode()).hexdigest()
    expected[ADDON]=OBJECT
    expected["hy41_flash"]=sha(host)
    require(expected["hy41_flash"]!=entries["hy41_flash"],"unmodified host")
    root=out/"candidate/build/engines/hy41"
    root.mkdir(mode=0o700,parents=True)
    for name in expected:
        dst=root/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        if name==MANIFEST:
            dst.write_text(pmod)
        else:
            src=host if name=="hy41_flash" else object_path if name==ADDON else BASE/name
            shutil.copy2(src,dst)
    seen=set()
    for line in pmod.splitlines():
        h,size,name=line.split()
        key="pmod/"+name
        require(Path(name).name==name and name not in seen and expected[key]==h and
                (root/key).stat().st_size==int(size),"corrupt module entry")
        seen.add(name)
    require(seen=={Path(k).name for k in expected if k.startswith("pmod/") and k!=MANIFEST},
            "unexpected module")
    (root/"runtime.sha256").write_text("".join(f"{h}  {n}\n" for n,h in expected.items()))
    (root/"BUILT").write_text("ok\n")
    runtime=sha(root/"runtime.sha256")
    require(compose.runtime(root,runtime)==expected,"failed fresh-copy verification")
    delta=sorted(k for k in expected if expected[k]!=entries.get(k))
    require(delta==sorted(["hy41_flash",MANIFEST,ADDON]),"unrelated runtime change")
    return dict(host=sha(host),runtime=runtime,delta=delta,modules=len(seen))


def main(out,object_path,prepare):
    require(out.parent==Z and out.resolve()==out and not out.exists() and
            re.fullmatch("r02-native-[a-z0-9.-]{1,48}",out.name),"new private R02 output required")
    inputs={**HELPERS,object_path:OBJECT,Path(__file__).resolve():sha(Path(__file__))}
    def verify():
        require(all(p.resolve()==p and p.is_file() and sha(p)==h for p,h in inputs.items()),
                "unexpected helper or kernel")
    verify()
    entries=compose.runtime(BASE,PIN)
    out.mkdir(mode=0o700)
    src=source(out)
    tree={str(p.relative_to(src)):sha(p) for p in (src/"tools/hy41_prompt.cpp",
         src/"tools/hy41_r02.hpp",src/"core/heat_frame.hpp")}
    record=dict(code=OBJECT,stock=STOCK,stage=tree,parent=PIN,supervisor=entries["guarded.py"],
                tool=sha(Path(__file__)),device_access=False)
    if not prepare:
        subprocess.run(["bash",compose.HY/"compile_host.sh",out/"host"],cwd=src,check=True)
        host=out/"host/hy41_flash"
        require(b"HY41R02 registered 2 IQ4_XS T2 kernels" in host.read_bytes(),"missing registration")
        record.update(stage(out,object_path,host,entries))
    verify()
    require(all(sha(src/k)==h for k,h in tree.items()) and compose.runtime(BASE,PIN)==entries,
            "source or baseline changed")
    subprocess.run(["sha256sum","-c","--quiet",out/"parent/staged.sha256"],cwd=out/"parent/source",check=True)
    (out/"inputs.sha256").write_text("".join(f"{h}  {p}\n" for p,h in inputs.items()))
    (out/"result.json").write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
    print("PASS offline R02",sha(out/"result.json"),record)


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("out",type=Path)
    parser.add_argument("object",type=Path)
    a=parser.parse_args()
    main(a.out,a.object,a.prepare)
