# SPDX-License-Identifier: AGPL-3.0-only
"""Offline pinned HF -> Qwen4 GGUF converter. No downloads or GPU. Default: print plan only.
Explicit --execute reads all 33 model shards, builds a pinned CPU quantizer and writes large files.
A verified GGUF layout is NOT a verified runtime, output-quality or speed result.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

from . import prepare

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT / "tools"))
import gguf_slice as gg  # existing streaming GGUF implementation

LLAMA = "1642219b9d39a152f273ed18627efc509affa075"
TAG = "VJ-LastKV-Preview-" + prepare.REV
PLE = "per_layer_token_embd.weight"
SPEC = ROOT / "tools/iron_rule/specs/models/qwen4_35b_a3b_udq4kxl_tp3.json"
# Git blob OIDs for the small regular HF files; tokenizer.json is an LFS SHA-256.
TOKENIZER = {
    "tokenizer.json": "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
    "tokenizer_config.json": "3d4cff7c4b6ccdd4b1eecebdd23568b6508997ca",
    "vocab.json": "c36b3f76fb349636411f482a284d25df1bf7fdd1",
    "merges.txt": "082fa0b34cdf962184f3a67d538477c5dc2ee7d8",
    "generation_config.json": "8fd7f7dbbded6006f8dd45e83fca0bafe48f4a04",
    "chat_template.jinja": "b197b4ac286fe3d94b5958305738eb4467f7fd0c",
}
RULES = [r"\.ffn_(gate|up)_exps\.weight$=Q4_K", r"\.ffn_down_exps\.weight$=Q5_K",
         r"\.indexer\.[qk]_proj\.weight$=BF16", r"\.ffn_gate_inp(_shexp)?\.weight$=F32",
         r"\.(ple|ssm)_conv1d\.weight$=F32", r"^per_layer_token_embd\.weight$=Q8_0"]
TYPE = {0:"F32",1:"F16",8:"Q8_0",12:"Q4_K",13:"Q5_K",14:"Q6_K",20:"IQ4_NL",30:"BF16"}


def expected():
    spec = json.loads(SPEC.read_bytes())
    indexed = [i for i in range(40) if i % 4 == 3]
    ret = {}
    for p in spec["patterns"]:
        name, dims = p["pattern"], p["shape"]
        if not name.startswith("blk.N."): ids=[None]
        elif p["drafter"]: ids=[40]
        elif ".ple_" in name: ids=[1]
        elif ".ssm_" in name or ".attn_qkv_gate." in name: ids=[i for i in range(40) if i not in indexed]
        elif ".attn_" in name and ".hc_attn_" not in name or ".indexer." in name: ids=indexed
        else: ids=range(40)
        for i in ids:
            key=name if i is None else name.replace("blk.N.",f"blk.{i}.")
            if key in ret and ret[key] != dims: raise ValueError(f"ambiguous sealed shape: {key}")
            ret[key]=dims
    if len(ret)!=spec["totals"]["total_tensors"]: raise ValueError("incomplete sealed table")
    return ret


def wanted(name, dims):
    if name=="token_embd.weight": return 30
    if name=="output.weight": return 14
    if name.endswith((".ffn_gate_exps.weight",".ffn_up_exps.weight")): return 12
    if name.endswith(".ffn_down_exps.weight"): return 13
    if ".indexer." in name and "_proj.weight" in name: return 30
    if len(dims)==1 or ".ffn_gate_inp" in name or "_conv1d.weight" in name: return 0
    return 8


def sha(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def check_checkout(src,stage):
    hashes=json.loads(Path(__file__).with_name("shards.json").read_bytes())
    for name,dig in {"config.json":prepare.CONFIG,"model.safetensors.index.json":prepare.INDEX,
                     "lastkv_alphas.safetensors":prepare.ALPHAS}.items(): prepare.checked(src/name,dig)
    index=json.loads((src/"model.safetensors.index.json").read_bytes())
    plan=prepare.manifest(json.loads((src/"config.json").read_bytes()),index)
    if plan["mtp_tensor_names"]!=31 or len(hashes)!=33 or set(index["weight_map"].values())!=set(hashes):
        raise ValueError("unexpected backbone or draft tensor index")
    stage.mkdir()
    for name,dig in hashes.items():
        prepare.checked(src/name,dig)
    for name,dig in TOKENIZER.items():
        if len(dig)==64: prepare.checked(src/name,dig)
        else:
            data=(src/name).read_bytes()
            if hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()!=dig:
                raise ValueError("tokenizer bundle did not match pinned revision: "+name)
    # No extra code or standalone safetensors (particularly lastkv_alphas) allowed in converter view.
    for name in [*hashes,*TOKENIZER,"config.json","model.safetensors.index.json"]:
        (stage/name).symlink_to((src/name).resolve())


def quant_args(binary, source, out):
    args=[str(binary),"--max-buffer-size","512","--token-embedding-type","BF16","--output-tensor-type","Q6_K"]
    for rule in RULES: args+=["--tensor-type",rule]
    return [*args,str(source),str(out),"Q8_0"]


def validate(header, quantized):
    if header.architecture()!="qwen4exp" or header.block_count() not in (40,41) or header.kv_map().get("general.name")!=TAG:
        raise ValueError("wrong GGUF trunk/identity; never substitute stock Qwen")
    spec=expected()
    found={t.name:t for t in header.tensors}
    if set(found)!=set(spec) or len(found)!=len(header.tensors):
        raise ValueError(f"converter/loader tensor-set mismatch: missing={sorted(set(spec)-set(found))[:8]} extra={sorted(set(found)-set(spec))[:8]}")
    for n,dims in spec.items():
        t=found[n]; typ=wanted(n,dims)
        if t.dims!=dims or t.offset%header.alignment or header.data_offset+t.offset+t.nbytes>header.file_size:
            raise ValueError("bad GGUF dimensions or payload bounds: "+n)
        # Quantization skips certain float tensors. Normalize these explicitly in streaming output.
        if quantized and t.ggml_type!=typ and not (typ in (0,30) and t.ggml_type in (0,1,30)):
            raise ValueError(f"quantizer output incompatible: {n} is {t.ggml_type}, need {typ}")
    return found


def transcribe(src,dst,h,ts):
    with src.open("rb") as f, dst.open("xb") as g:
        kv = h.kv_entries if len(ts)>1 else [e for e in h.kv_entries if e[0] in ("general.architecture","general.alignment","general.name")]
        g.write(b"GGUF"+struct.pack("<IQQ",h.version,len(ts),len(kv)))
        for key,vt,_,raw in kv:
            g.write(gg._pack_str(key)+struct.pack("<I",vt)+raw)
        entries=[]; off=0
        for t in ts:
            typ=wanted(t.name,t.dims); off=gg.align_up(off,h.alignment)
            g.write(gg._pack_str(t.name)+struct.pack("<I",len(t.dims))+struct.pack(f"<{len(t.dims)}Q",*t.dims)+struct.pack("<IQ",typ,off))
            entries.append((t,typ,off));off+=gg.tensor_nbytes(t.dims,typ)
        begin=gg.align_up(g.tell(),h.alignment)
        for t,typ,off in entries:
            g.write(bytes(begin+off-g.tell()));f.seek(h.data_offset+t.offset)
            if t.ggml_type==typ: gg._copy_chunked(f,g,t.nbytes);continue
            import numpy as np
            left=t.nbytes
            while left:
                a=gg._read_exact(f,min(left,1<<22));left-=len(a)
                if t.ggml_type==30: x=(np.frombuffer(a,dtype="<u2").astype("<u4")<<16).view("<f4")
                else: x=np.frombuffer(a,dtype="<f2" if t.ggml_type==1 else "<f4").astype("<f4")
                if not np.all(np.isfinite(x)): raise ValueError("nonfinite float tensor "+t.name)
                if typ==0: g.write(x.tobytes());continue
                bits=x.view("<u4"); g.write(((bits+0x7fff+((bits>>16)&1))>>16).astype("<u2").tobytes())


def execute(checkpoint,llama,out):
    if out.exists(): raise ValueError("output must not exist")
    parent=out.parent
    if not parent.is_dir() or shutil.disk_usage(parent).free < (210 << 30):
        raise ValueError("need existing output parent with at least 210 GiB scratch free, excluding checkpoint")
    env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_DATASETS_OFFLINE="1")
    env.pop("NO_LOCAL_GGUF",None)
    def run(args): subprocess.run(list(map(str,args)),check=True,env=env)
    with tempfile.TemporaryDirectory(prefix=".vj-lastkv-",dir=parent) as tmp:
        tmp=Path(tmp);stage=tmp/"model"; code=tmp/"llama"; build=tmp/"build"
        check_checkout(checkpoint,stage)
        # Use the commit objects, NOT the user's working tree or a stale quantizer from PATH.
        run(["git","-c","protocol.file.allow=always","clone","--local","--no-checkout","--",llama,code])
        run(["git","-C",code,"-c","core.hooksPath=/dev/null","checkout","--detach",LLAMA])
        if subprocess.check_output(["git","-C",code,"rev-parse","HEAD"],text=True).strip()!=LLAMA:
            raise ValueError("wrong llama.cpp source version")
        run(["cmake","-S",code,"-B",build,"-DCMAKE_BUILD_TYPE=Release","-DBUILD_SHARED_LIBS=OFF","-DGGML_CUDA=OFF","-DGGML_HIP=OFF","-DGGML_VULKAN=OFF","-DFETCHCONTENT_FULLY_DISCONNECTED=ON","-DLLAMA_BUILD_TOOLS=ON"])
        run(["cmake","--build",build,"--target","llama-quantize","-j","2"])
        bf=tmp/"adapted.bf16.gguf"; mixed=tmp/"adapted.mixed.gguf"
        run([sys.executable,code/"convert_hf_to_gguf.py",stage,"--outtype","bf16","--model-name",TAG,"--outfile",bf])
        validate(gg.parse_gguf_header(bf),False)
        run(quant_args(build/"bin/llama-quantize",bf,mixed))
        bf.unlink()  # only our scratch artifact; free space before writing the two verified outputs
        h=gg.parse_gguf_header(mixed); pool=validate(h,True)
        gpu,ple="adapted-qwen4.gguf","adapted-ple.gguf"
        transcribe(mixed,tmp/gpu,h,[v for n,v in pool.items() if n!=PLE])
        transcribe(mixed,tmp/ple,h,[pool[PLE]])
        # Re-read physical output headers; do not mark model support before live qualification.
        check={}
        for name in (gpu,ple):
            hdr=gg.parse_gguf_header(tmp/name)
            for t in hdr.tensors:
                if t.name in check or t.ggml_type!=wanted(t.name,t.dims) or hdr.data_offset+t.offset+t.nbytes>hdr.file_size:
                    raise ValueError("final GGUF check failed: "+t.name)
                check[t.name]=t.dims
        if check!=expected(): raise ValueError("invalid final GGUF set")
        meta={"checkpoint":prepare.REV,"llama_cpp":LLAMA,"general_name":TAG,
              "shards_verified":33,"model_tensors":len(check),"files":{n:sha(tmp/n) for n in (gpu,ple)},
              "runtime_qualified":False}
        (tmp/"conversion.json").write_text(json.dumps(meta,indent=2)+"\n")
        out.mkdir()  # exclusive; manifest last, published only after both complete
        for name in (gpu,ple,"conversion.json"): os.link(tmp/name,out/name)
        return meta


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True,type=Path);p.add_argument("--llama",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path);p.add_argument("--execute",action="store_true")
    a=p.parse_args()
    plan={"action":"plan only; add --execute for full offline conversion","converter_revision":LLAMA,
          "checkpoint_revision":prepare.REV,"source":"33 verified HF shards + pinned tokenizer; adapter excluded from GGUF conversion",
          "adapter":"pack separately with tools.q4.lastkv.prepare","free_scratch_gib":210,"loader_tensor_count":len(expected()),
          "runtime_qualified":False,"quantizer_example":quant_args("PINNED-CPU-llama-quantize","adapted.bf16.gguf","adapted.mixed.gguf")}
    print(json.dumps(execute(a.checkpoint.resolve(),a.llama.resolve(strict=True),a.out.resolve()) if a.execute else plan,indent=2))
