#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Isolated CPU assembly for previously audited diagnostic source variants.

Build from the thermal90 archive. Require an independently reviewed parent
runtime pin plus a local copy of that runtime's native heat frame. The only
changes allowed to raw5 in the parent are the host, guard, and reviewed status
adapter. No deployment.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
HY=HERE.parent
D=HY/"determinism"
G=D/"g"
C=D/"cancel"
F=HERE/"final"
B=Path(os.environ["DEV_BULK"]).resolve()/"builds/hy41/cert-1229-1229"
RAW=B/"raw5/build/engines/hy41"
PROJECT=Path("/srv/dev/projects/hy41-flash")
PINNED=Path(os.environ["VEGAJET_HY41_PIN"]).resolve()
RAW_PIN="ce3912489999927d05c491e2bb48ff34c6383fe5996dcfc5edcc6e3bca470bec"
NONTHERMAL={
    "baseline":"d3c9f7ae7f8dcf308a714cd3321eb1399c59f0efd78af6d138d84f3e5b97d382",
    "cancel":"214b3e50e973c000e29a1cf5b190d61b3fd28636b35a8fad98decb15813b548f",
    "g":"573b954b3392231976ad348e99cbd0b5b2d3b9364399f341b6e47aed03184a3e",
    "r03":"61daf5f14d115bc16163dc9867cc4e7567d4745d24a778160f29c4b3a9bc4074",
}
SOURCES={
    PINNED/"source.tgz":"024cdd7cf494505e3a3a7621719b065ce05e6ec3f9580b65ba73ac5cae6e546d",
    D/"raw.patch":"01bc0a7c938f5a677cfc9c3013a2a1c91c2006a81c2d404e0aea3984e339e6b7",
    D/"pinned.sha256":"100e93e8b8bda27f8f4d3d7135df37b82120bda356c04dca5017679f1b485c8d",
    HY/"compile_host.sh":"23d25cfbd61ebe6f50475d2d7f1039721020ccae032984829d664b228e70f288",
    HY/"patch_heat.py":"c73ba10296d010adf4e56fa568c695436880be28cea08296fb8f3b68ff0a4fbf",
    HY/"heat_frame.hpp":"af252c76b456d1fb698de8b345866356ee57b13632375996a8894f9e2e53ab0e",
    HY/"guarded.py":"36cccc3c9fc3ce2d78881dcb9db0d3a80a8ca8112fc9a0b532b72323a2ef6253",
    F/"raw5.sha256":"83de1102946ad25cf80ba4f117f3351ed211b4086e42f512aa68af947b7fa0bc",
}
BRANCH={
    "g":{G/"native.py":"253d665dd45b6e89d2febcbf852fe07843cfd35269785709fd63644fd6791103",
         G/"bridge.hpp":"ab937dbbf217f7376fb7b1c0664227ac8e65ff14ca397b4a300d9e7f7c80d2f3",
         G/"source.sha256":"3b3fff0ac55eec531d82fcc480c81cf7743e69b32c60ec183d1d2ccfe73c781d"},
    "r03":{F/"reader_cut.hpp":"bb744fb44ad3477e6602bd629044e4fd8cc0784f5a5e46a1bbcb54d5371691e0",
           F/"reader_cut.patch":"6e8790807159cd26ba47c9c59b4b9bb7aa15879f73606cef23895a55cc6917fd"},
    "cancel":{C/"prefill.patch":"5961d63671d9544720037964a0fff94866dd878303cd03b86fbc0e18c310e539",
              C/"strict.py":"f281e886792d44de6df9c3c9bdc8678d7a6ea3b6378be58fcadc53a9daedf363"},
}
TEMPLATES={
    "baseline":(RAW,RAW_PIN),
    "cancel":(RAW,RAW_PIN),
    "g":(B/"raw/g-runtime5bridge/build/engines/hy41",
         "bc2ef29211937500670754c9789ea1d2d75f9cf0f62c3942851276c61773281a"),
    "control":(B/"raw/r03/control-3-sealed/build/engines/hy41",
               "61f9360b7d7ebc905d47027fffbcfaa0b55d940e1a689ee66dc5b74a4e31a7b6"),
    "cut":(B/"raw/r03/cut-3-sealed/build/engines/hy41",
           "c8bc76449714f89a1c673f9fb8a9d48ee31d3912ac7574e3ae0da348fee7080b"),
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def runtime(path,pin):
    require(path.is_relative_to(B) and path.resolve()==path and
            sha(path/"runtime.sha256")==pin and (path/"BUILT").read_bytes()==b"ok\n",
            "wrong authenticated runtime")
    entries={}
    for line in (path/"runtime.sha256").read_text().splitlines():
        digest,name=line.split("  ",1)
        p=path/name
        require(not Path(name).is_absolute() and ".." not in Path(name).parts and name not in entries and
                Path(name).as_posix()==name and p.resolve()==p and p.is_file() and sha(p)==digest,
                "changed runtime member "+name)
        entries[name]=digest
    return entries


def host_inputs(out,source,profile):
    # The returned digest excludes exactly one separately attested file.
    names=["core/heat_frame.hpp","core/hy41_serve.hpp","tools/hy41_engine.cpp",
           "tools/hy41_prompt.cpp","tools/hy41_prompt.hpp","tools/hy41_engine_rows.inc",
           "tools/hy41_determinism.hpp"]
    if profile=="r03":
        names.append("tools/hy41_reader_cut.hpp")
    if profile=="g":
        names=["core/hy41_serve.hpp","core/heat_frame.hpp","core/hy41_g_bridge.hpp",
               "core/hy41_document.hpp","core/hy41_sessions.hpp","core/hy41_sessions.cpp",
               "tools/hy41_engine.cpp","tools/hy41_engine_rows.inc","tools/hy41_prompt.cpp",
               "tools/hy41_prompt.hpp","tools/hy41_determinism.hpp"]
    lines={k:f"{sha(source/k)}  {k}\n" for k in names}
    (out/"staged.sha256").write_text("".join(lines.values()))
    del lines["core/heat_frame.hpp"]
    require(hashlib.sha256("".join(lines.values()).encode()).hexdigest()==NONTHERMAL[profile],
            "non-thermal host sources differ from the audited profile")


ADAPTER_NEW="fb25f511e821be307d4d2616fb5333f8810968aec1eb9184001d7c594a729f19"


def adapter(template,base,profile,pulse):
    """Carry over only the verified heat reader and /health branch.

    The G adapter advertises RAM slot limits alongside the stock fields.
    Its old /health arm must equal upstream plus that precise addition.
    """
    filename="hy41_serve.py"
    if pulse=="0":
        return (template/filename).read_bytes()
    require(sha(base/filename)==ADAPTER_NEW,"unreviewed parent adapter")
    original=(RAW/filename).read_text()
    parent=(base/filename).read_text()
    result=(template/filename).read_text()
    def section(source,start,stop):
        require(source.count(start)==source.count(stop)==1,"ambiguous adapter bounds")
        return source[source.index(start):source.index(stop,source.index(start))]
    check=original
    for start,stop in (("def heat():\n","class Engine:\n"),
                       ("        elif u == '/health':","        elif u == '/v1/models':")):
        old=section(original,start,stop)
        new=section(parent,start,stop)
        check=check.replace(old,new,1)
        if profile=="g" and "health" in start:
            key="'parked_slots': 0,"
            extra=" 'g_session_mib': a.session_mib, 'g_session_slots': a.session_slots,"
            require(old.count(key)==new.count(key)==1,"ambiguous slot fields")
            old=old.replace(key,key+extra,1)
            new=new.replace(key,key+extra,1)
        require(old==section(result,start,stop),"competing adapter modifications")
        result=result.replace(old,new,1)
    require(check==parent,"parent changed outside of heat and health")
    compile(result,filename,"exec")
    return result.encode()

PULSE_ADAPTERS={"baseline":ADAPTER_NEW,"cancel":ADAPTER_NEW,
                "g":"438aec3f62433873538fe6861b713089f0e332599b4a4c39adec7ce1898178c7",
                "control":"570a977489ec52b7db9f6291f79ff6bebd6d18d51b20bc4201f1d8cf89d8bb03",
                "cut":"570a977489ec52b7db9f6291f79ff6bebd6d18d51b20bc4201f1d8cf89d8bb03"}


def stage(out,profile,base,host,pulse):
    template,pin=TEMPLATES[profile]
    entries=runtime(template,pin)
    folder=out/profile/"build/engines/hy41"
    folder.mkdir(mode=0o700,parents=True,exist_ok=False)
    for name in entries:
        target=folder/name
        target.parent.mkdir(parents=True,exist_ok=True)
        if name=="hy41_serve.py" and pulse=="1":
            target.write_bytes(adapter(template,base,profile,pulse))
            shutil.copymode(template/name,target)
            entries[name]=sha(target)
            require(entries[name]==PULSE_ADAPTERS[profile],"unreviewed response adapter")
            continue
        src=host if name=="hy41_flash" else base/name if name=="guarded.py" else template/name
        shutil.copy2(src,target)
        if name in ("hy41_flash","guarded.py"):
            entries[name]=sha(target)
    (folder/"runtime.sha256").write_text("".join(f"{h}  {n}\n" for n,h in entries.items()))
    (folder/"BUILT").write_text("ok\n")
    result=sha(folder/"runtime.sha256")
    require(runtime(folder,result)==entries,"inconsistent profile runtime")
    return result


def build(a):
    pulse=os.environ.get("HY41_HEAT_AUDIT","0")
    require(pulse in ("0","1"),"unknown HY41_HEAT_AUDIT value")
    profile=a.profile
    base=a.base.resolve(strict=True)
    require(a.output.is_absolute() and a.output.resolve()==a.output and
            a.output.is_relative_to(B) and a.output!=B and not a.output.is_relative_to(base),
            "fresh absolute private build under the campaign root required")
    require((pulse=="0")==(a.pin==RAW_PIN),"parent heartbeat profile mismatch")
    original=runtime(RAW,RAW_PIN)
    approved=runtime(base,a.pin)
    exempt={"hy41_flash","guarded.py","hy41_serve.py"}
    require(original.keys()==approved.keys() and
            all(approved[k]==v for k,v in original.items() if k not in exempt),
            "unreviewed changes outside the parent host, adapter and guard")
    source_parent,=base.glob("source.*/core/heat_frame.hpp")
    require(sha(source_parent)==a.heat,"parent frame digest differs")
    inputs={**SOURCES,**BRANCH.get(profile,{}),base/"runtime.sha256":a.pin,source_parent:a.heat,
            Path(__file__).resolve():sha(Path(__file__))}
    if pulse=="1":
        require(a.generator and a.dispatch and approved["guarded.py"]!=original["guarded.py"] and
                approved["hy41_serve.py"]==ADAPTER_NEW and
                approved["hy41_flash"]!=original["hy41_flash"],"unreviewed pulse parent")
        inputs[HY/"thermal/pulse.py"]=a.generator
        inputs[HY/"thermal/dispatch.hpp"]=a.dispatch
        inputs[HY/"hy41_serve.py"]=ADAPTER_NEW
        inputs[base/"hy41_serve.py"]=ADAPTER_NEW
    else:
        require(a.generator is None and a.dispatch is None,"unused guard parameters")
    for p,d in inputs.items():
        require(sha(p)==d,"unexpected source "+str(p))
    out=a.output
    out.mkdir(mode=0o700)
    source=out/"source"
    source.mkdir(mode=0o700)
    os.environ.update(TMPDIR=str(out),PYTHONDONTWRITEBYTECODE="1")
    (out/"inputs.sha256").write_text("".join(f"{h}  {p}\n" for p,h in inputs.items()))
    def run(*cmd,work=source):
        subprocess.run(cmd,cwd=work,check=True)
    def apply(path):
        with path.open("rb") as f:
            subprocess.run(["patch","--batch","--forward","--fuzz=0","-p1"],cwd=source,check=True,stdin=f)
    run("tar","xzf",PINNED/"source.tgz")
    run("sha256sum","--quiet","-c",D/"pinned.sha256")
    apply(D/"raw.patch")
    run(sys.executable,"-B",HY/"patch_heat.py")
    run("sha256sum","--quiet","-c",F/"raw5.sha256")
    if pulse=="1":
        run(sys.executable,"-B",HY/"thermal/pulse.py",source,source/"build-guarded.py")
        require(sha(source/"build-guarded.py")==approved["guarded.py"],"host and supervisor disagree")
    require(sha(source/"core/heat_frame.hpp")==a.heat,"generated frame differs")
    compiler=HY/"compile_host.sh"
    if profile=="cancel":
        apply(C/"prefill.patch")
    elif profile=="r03":
        shutil.copyfile(F/"reader_cut.hpp",source/"tools/hy41_reader_cut.hpp")
        apply(F/"reader_cut.patch")
    elif profile=="g":
        run("sha256sum","--quiet","-c",G/"source.sha256",work=PROJECT/"spg/src")
        run(sys.executable,"-B",G/"native.py",PROJECT,out)
        compiler=out/"compile_g.sh"
    host_inputs(out,source,profile)
    modes=["control","cut"] if profile=="r03" else [profile]
    adapters={}
    for mode in modes:
        template,pin=TEMPLATES[mode]
        reviewed=runtime(template,pin)["hy41_serve.py"] if pulse=="0" else PULSE_ADAPTERS[mode]
        path=out/(mode+"-adapter.py")
        path.write_bytes(adapter(template,base,mode,pulse))
        require(sha(path)==reviewed,"unreviewed adapter "+mode)
        adapters[mode]=reviewed
    result=dict(profile=profile,thermal=int(pulse),heat=a.heat,supervisor=approved["guarded.py"],
                parent=a.pin,staged=sha(out/"staged.sha256"),inputs=sha(out/"inputs.sha256"),
                adapters=adapters)
    if not a.prepare:
        run("bash",compiler,out/"build")
        host=out/"build/hy41_flash"
        result["host"]=sha(host)
        if profile=="baseline":
            require(result["host"]==approved["hy41_flash"],"parent host did not reproduce")
        else:
            require(result["host"]!=approved["hy41_flash"],"candidate code absent")
        result["runtime"]={m:stage(out,m,base,host,pulse) for m in modes}
        if profile=="baseline":
            require(result["runtime"]["baseline"]==a.pin,"parent manifest not reproduced")
    run("sha256sum","--quiet","-c",out/"inputs.sha256")
    run("sha256sum","--quiet","-c",out/"staged.sha256")
    require(runtime(base,a.pin)==approved and sha(source/"core/heat_frame.hpp")==a.heat,
            "changed parent during build")
    (out/"composition.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print(json.dumps(result,sort_keys=True))


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--pin",required=True)
    parser.add_argument("--heat",required=True)
    parser.add_argument("--generator")
    parser.add_argument("--dispatch")
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("profile",choices=NONTHERMAL)
    parser.add_argument("output",type=Path)
    build(parser.parse_args())
