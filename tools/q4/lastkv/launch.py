# SPDX-License-Identifier: AGPL-3.0-only
"""Plan by default. Launch only on an explicitly reserved local gfx906 rig.
The ordinary launcher is intentionally NOT changed. Does not install/deploy,
modify clocks or thermals, or enable customer traffic or cache parking.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from . import convert, prepare


def command(a):
    if a.ctx not in (8192,16384,128000,250000,500000) or not 1<=a.chats<=16:
        raise ValueError("use a short parity window first, then staged contexts and at most 16 slots")
    if not (1<=a.port<=65535 and 1<=a.seconds<=21600): raise ValueError("invalid port or lease duration")
    return ["gpuq","run","--exclusive","--wait","0","--max-sec",str(a.seconds),"--stop-on-disconnect",
            *(["--campaign","--reason","lastkv-qualification"] if a.seconds>1800 else []),
            "--purpose","qwen4-lastkv-qualification","--desc","Experimental local LastKV qualification","--",
            str(a.build/"vj_q4_serve"),"--kdir",str(a.build),"--gguf",str(a.pack/"adapted-qwen4.gguf"),
            "--ple-gguf",str(a.pack/"adapted-ple.gguf"),"--experimental-long-qsa",
            "--experimental-lastkv",str(a.sidecar),"--max-chats",str(a.chats),"--max-ctx",str(a.ctx),
            "--lookup","0","--drafts","0","--cache-gb","0","--port",str(a.port)]


def verify(a):
    m=json.loads((a.pack/"conversion.json").read_bytes())
    files=m.get("files",{})
    if (m.get("checkpoint")!=prepare.REV or m.get("general_name")!=convert.TAG or m.get("shards_verified")!=33
            or set(files)!={"adapted-qwen4.gguf","adapted-ple.gguf"}):
        raise ValueError("missing matched conversion receipt; ordinary fleet weights are not interchangeable")
    for f,h in files.items(): prepare.checked(a.pack/f,h)
    with a.sidecar.open("rb") as f:
        hdr,_=prepare.header(f)
        ident=json.loads(hdr["__metadata__"]["vj.lastkv"])
        if ident["checkpoint_revision"]!=prepare.REV: raise ValueError("wrong sidecar revision")
        digest=hashlib.sha256()
        for block in iter(lambda:f.read(4<<20),b""): digest.update(block)
        if digest.hexdigest()!="fce19d5b5e825a2809c8813629dbfaffba33b06543667390ec800dba0b9e8592":
            raise ValueError("wrong trained adapter payload")
    if not ((a.build/"vj_q4_serve").is_file() and (a.build/"vj_q4_lastkv.co").is_file()):
        raise ValueError("missing isolated long-QSA server or trained consumer kernel")


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--build",type=Path,required=True)
    p.add_argument("--pack",type=Path,required=True);p.add_argument("--sidecar",type=Path,required=True)
    p.add_argument("--ctx",type=int,default=8192);p.add_argument("--chats",type=int,default=1)
    p.add_argument("--port",type=int,default=18090);p.add_argument("--seconds",type=int,default=1200)
    p.add_argument("--verify",action="store_true",help="verify artifacts without accessing a device")
    p.add_argument("--execute",action="store_true",help="verify then acquire an exclusive local gpuq lease")
    a=p.parse_args()
    for name in ("pack","sidecar","build"): setattr(a,name,getattr(a,name).resolve())
    cmd=command(a)
    if a.execute or a.verify: verify(a)
    if not a.execute:
        print(json.dumps({"launch_argv":cmd,"verified":a.verify,"started":False},indent=2));return 0
    if not shutil.which("gpuq"): raise ValueError("required gpuq lease manager not found")
    # Certified startup sets the permitted switches itself; do not inherit an experiment.
    import os
    env={k:v for k,v in os.environ.items() if not k.startswith("VJ_Q4_")}
    return subprocess.call(cmd,env=env)


if __name__=="__main__":
    try: raise SystemExit(main())
    except (ValueError,KeyError,OSError) as exc: raise SystemExit(str(exc))
