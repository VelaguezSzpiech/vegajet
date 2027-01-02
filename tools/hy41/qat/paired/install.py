# SPDX-License-Identifier: AGPL-3.0-only
"""Compose the reviewed Q07 host probe and one-turn API on authenticated raw6g."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
B=Path("/srv/dev-bulk/builds/hy41/cert-1229-1229")
A=B/"qat_capture2"
PILOT=A/"pilot"
CORPUS="8ba1cf0c80472c9ff8212b79aeb78ab78d9058ef0c925e04f29a66f912f38bd7"
HEADER="4a36bd1cbc9f6c0532acfa9d56099f7985ed6b1158cd57fa0cde1beaff3a22b4"
PATCH="ec2a28733632b897d636c42ed8c35d66871fd6e0b26c5c75036dbd89f7eef9e0"
ADAPTER="fb25f511e821be307d4d2616fb5333f8810968aec1eb9184001d7c594a729f19"
BASE=B/"raw6g/build/engines/hy41"
SOURCES={"tools/hy41_engine.cpp":"4198750de3e838436f1f2e7ad2f91d6d2aa002395dff0c77c04d6fe819ccb618",
         "tools/hy41_engine_rows.inc":"a33e481ea8f95b23863935cda04419abca4813c52b3a00128159aae77e98c995"}


def require(ok,why):
    if not ok:
        raise ValueError(why)


def checked(path,pin):
    require(path.is_file() and path.resolve()==path,"unsafe source "+str(path))
    data=path.read_bytes()
    require(hashlib.sha256(data).hexdigest()==pin,"bad source "+str(path))
    return data


def roster(pilot=PILOT):
    meta=json.loads(checked(pilot/"corpus.json",CORPUS))
    names={}
    prompts=set()
    counts={"train":0,"eval":0,"heldout":0}
    for name,row in sorted(meta.items()):
        split=row["split"]
        counts[split]+=1
        require(row["language"]=="en" and row["repository"]==dict(train="jinja2",eval="click",
                heldout="packaging")[split] and name.startswith("q07-"+split+"-"+row["repository"]+"-")
                and row["stop"]==[120025,120000],"unrecognized Q07 split")
        folder=pilot/split/name
        checked(folder/"turn.txt",row["turn"])
        if split=="heldout":
            require(all(not (folder/f).exists() and not (folder/f).is_symlink()
                        for f in ("request","wire")),"held-out material submitted")
            continue
        data=checked(folder/"request",row["request"])
        key,budget,*token=data.decode("ascii").split()
        ids=tuple(map(int,token))
        require(key==name and budget=="192" and 0<len(ids)<=320
                and all(0<=i<120832 for i in ids) and ids not in prompts,"invalid or duplicate request")
        prompts.add(ids)
        tail=" ".join(map(str,ids))
        require(data==f"{name} 192 {tail}\n".encode(),"noncanonical request")
        wire=f"GEN {name} 192 0 120025,120000 {len(ids)} {tail} off\n"
        checked(folder/"wire",hashlib.sha256(wire.encode()).hexdigest())
        names[name]=row["request"]
    require(counts==dict(train=4,eval=2,heldout=2),"roster drift")
    return names


def replace(text,old,new):
    require(text.count(old)==1,"stale insertion point "+old[:54])
    return text.replace(old,new)


def adapter():
    code=checked(BASE/"hy41_serve.py",ADAPTER).decode()
    line="TEMPLATES = TemplateTokenCache(T)"
    policy=(HERE/"policy.py").read_text()
    code=replace(code,line,policy+f"\nQ07 = Q07Admission({roster()!r}, a, H, STOPS, os.environ)\n"+line)
    line="            if not isinstance(q, dict): raise Bad('a JSON object is needed')"
    code=replace(code,line,line+"\n            Q07.validate(self.path, q)")
    # Claim before acquiring the engine lock. A refused second request cannot
    # consume a native job or strand the lock.
    line="        queued = time.monotonic()"
    code=replace(code,line,"        i = Q07.claim(ids, new, drafts, policy)\n"+line)
    code=replace(code,"        i = uuid.uuid4().hex[:12]; q = self.jobs[i]","        q = self.jobs[i]")
    compile(code,"hy41_serve.py","exec")
    return code.encode()


BEGIN="""        require(eligible && !active && lease.empty() && approved(id,ids,n) &&
                job_id(variable("GPUQ_JOB_ID")) && variable("GPUQ_CARDS")=="0,1,2" &&
                variable("HY41_TRACE_COMMITTED")=="1" && variable("HY41_RESET_FAR_PADDING")=="1" &&
                !variable("HY41_PULSE_SOCKET").empty() && variable("HY41_Q07_PRIVATE_DIR").empty() &&
                variable("LD_PRELOAD").empty() && variable("HY41_OVERLAY_NEED").empty());
        lease=variable("GPUQ_JOB_ID");
        name=id;
"""


FINISH=r'''        require(active && lease==variable("GPUQ_JOB_ID"));
        for (size_t i=0;i<made.size();++i) {
            const bool stop=made[i]==120025 || made[i]==120000;
            require(made[i]<kVocab && (!stop || i+1==made.size()) && (i+1<made.size() || stop || made.size()==budget));
        }
        Descriptor root(::open(repository,directory_flags));
        root.private_dir();
        const auto sha=publish(root.fd,lease,header,rows);
        require(std::printf("HY41Q07 case=ask-%s job=%s frames=%zu bytes=%zu sha256=%s\n",
                            name.c_str(),lease.c_str(),rows.size(),sizeof header+rows.size()*sizeof(Frame),
                            sha.c_str())>0 && !std::fflush(stdout));
'''


def header():
    text=checked(HERE.parent/"capture.hpp",HEADER).decode()
    entries="".join(f'    {{"{k}","{v}"}},\n' for k,v in roster().items())
    table="inline constexpr const char* approved_corpus[][2]={\n"+entries+"};\n"
    text=replace(text,"struct Capture {",table+"}\n"+(HERE/"binding.hpp").read_text()+
                 "\nnamespace vegajet::hy41::q07 {\nstruct Capture {")
    text=replace(text,"    std::string dir;","    std::string lease,name;")
    text=text[:text.index("        const char* root=")]+BEGIN+text[text.index("        prompt=ids.size();"):]
    text=text[:text.index("        const auto tmp=dir+")]+FINISH+text[text.index("        active=false;"):]
    require("std::ifstream in" not in text and "if (!root)" not in text,"unsealed legacy path")
    return text.encode()


def install(src):
    for path,pin in SOURCES.items():
        checked(src/path,pin)
    digest=checked(A/"tap.patch",PATCH)
    subprocess.run(["patch","-p1","--fuzz=0","--batch","--forward"],cwd=src,input=digest,check=True)
    target=src/"tools/hy41_q07.hpp"
    checked(target,HEADER)
    target.write_bytes(header())
    path=src/"tools/hy41_engine_rows.inc"
    text=replace(path.read_text(),"        trace_v2.active && !trace_v2.details && !switched",
                 "        context==262144 && trace_kv==8 && ask.stop==std::vector<uint32_t>{120025,120000} &&\n"
                 "        trace_v2.active && !trace_v2.details && !switched")
    path.write_text(text)
    return [*SOURCES,"tools/hy41_q07.hpp"]
