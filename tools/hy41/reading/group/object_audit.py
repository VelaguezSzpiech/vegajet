#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Inspect the two gfx906 T2 exports and the effective 72-kernel registry offline."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import struct
import msgpack

STOCK="f1d87faa6d8bb545b7e8a584e81e980a515a4807d9acd036d959fb4243a27b8d"
OBJECT="a73ba2e861ec9d774d1eb39d513094656f60e8ea7d78da2c091059120cbdfd69"
TARGETS={
    "vj_hy41_pre_up_iq4xs_v7_t2":(8856,22584,38,100),
    "vj_hy41_pre_down_iq4xs_v7_t2":(8720,22620,40,88),
}
HEADER=struct.Struct("<16sHHIQQQIHHHHHH")
SECTION=struct.Struct("<IIQQQQIIQQ")
SEGMENT=struct.Struct("<IIQQQQQQ")
SYMBOL=struct.Struct("<IBBHQQ")


def require(ok,why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def part(data,start,size):
    require(0<=start<=start+size<=len(data),"ELF range out of bounds")
    return data[start:start+size]


def cstring(table,start):
    stop=table.index(0,start)
    return table[start:stop].decode("ascii")


def image(data):
    ident,kind,machine,_,_,ph,sh,_,ehsize,pwidth,np,swidth,ns,strtab=HEADER.unpack_from(data)
    require(ident[:8]==b"\x7fELF\x02\x01\x01\x40" and kind==3 and machine==224 and
            ehsize==HEADER.size and swidth==SECTION.size and pwidth==SEGMENT.size,
            "unsupported ELF or machine")
    segments=[item for item in SEGMENT.iter_unpack(part(data,ph,np*pwidth)) if item[0]==1]
    require(bool(segments),"no PT_LOAD segments")
    used=max(p[3]+p[6] for p in segments)-min(p[3] for p in segments)
    size=(used+4095)&~4095
    sec=list(SECTION.iter_unpack(part(data,sh,ns*swidth)))
    def payload(i):
        require(0<=i<len(sec),"bad section index")
        return part(data,sec[i][4],sec[i][5])
    names=payload(strtab)
    idx={cstring(names,s[0]):i for i,s in enumerate(sec)}
    require(len(idx)==len(sec),"ambiguous section name")
    note=payload(idx[".note"])
    name,n,typ=struct.unpack_from("<III",note)
    require((name,typ)==(7,32) and note[12:19]==b"AMDGPU\0" and (20+n+3)&~3==len(note),
            "unexpected AMDGPU note")
    decoded=msgpack.unpackb(part(note,20,n),raw=False)
    require(decoded["amdhsa.target"]=="amdgcn-amd-amdhsa--gfx906","wrong device architecture")
    kernels=decoded["amdhsa.kernels"]
    meta={k[".name"]:k for k in kernels}
    require(len(meta)==len(kernels),"duplicate metadata")
    registries=[]
    for table in (".dynsym",".symtab"):
        index=idx[table]
        strings=payload(sec[index][6])
        entries={}
        for off,info,_,sindex,addr,count in SYMBOL.iter_unpack(payload(index)):
            symbol=cstring(strings,off)
            if info&15!=2 and not symbol.endswith(".kd"):
                continue
            desc=symbol.endswith(".kd")
            require(symbol not in entries and sindex==idx[".rodata" if desc else ".text"],
                    "ambiguous or misplaced symbol")
            raw=part(payload(sindex),addr-sec[sindex][3],count)
            require(count==64 if desc else count>0 and count%4==0,"invalid symbol extent")
            entries[symbol]=(addr,raw)
        registries.append(entries)
    a,b=registries
    require(a==b and set(a)==set(meta)|{n+".kd" for n in meta},
            "dynamic, static or metadata export disagreement")
    records={}
    for name in meta:
        addr,code=a[name]
        ptr,kd=a[name+".kd"]
        offset,=struct.unpack_from("<q",kd,16)
        require(ptr+offset==addr,"descriptor does not point to its own code")
        k=meta[name]
        require(k[".symbol"]==name+".kd","mislabeled kernel descriptor")
        abi=struct.unpack_from("<III",kd)
        require(abi==tuple(k["."+s] for s in ("group_segment_fixed_size",
               "private_segment_fixed_size","kernarg_segment_size")),"descriptor and metadata disagree")
        # Entry PC depends on placement of other functions and is checked above.
        records[name]=(digest(code),len(code),digest(kd[:16]+kd[24:]),k)
    return records,size


def verify(stock,addon):
    require(digest(stock)==STOCK and digest(addon)==OBJECT,"module pin mismatch")
    old,before=image(stock)
    new,added=image(addon)
    require(len(old)==72 and set(new)==set(TARGETS) and added==61440,"unexpected overlay or image size")
    for name,(control,expected,v,s) in TARGETS.items():
        a,b=old[name],new[name]
        require(a[0]!=b[0] and a[1]==control and b[1]==expected,"wrong target body")
        x,y=a[3],b[3]
        require(x[".args"]==y[".args"]==[{".offset":0,".size":80,".value_kind":"by_value"}],
                "kernel argument mismatch")
        for key,value in dict(kernarg_segment_size=80,kernarg_segment_align=8,
            group_segment_fixed_size=0,private_segment_fixed_size=0,max_flat_workgroup_size=256,
            wavefront_size=64,sgpr_spill_count=0,vgpr_spill_count=0).items():
            require(x["."+key]==y["."+key]==value,"wrong ABI or resource use "+key)
        require(y[".vgpr_count"]==v and y[".sgpr_count"]==s,"wrong register counts")
    loaded={**old,**new}
    require(set(loaded)==set(old) and {n for n in old if old[n]!=loaded[n]}==set(TARGETS),
            "unexpected registration delta")
    return dict(image_bytes=added,stock_expert_image_bytes=before,t2=sorted(new),
                unmodified=len(loaded)-len(new),stock=STOCK,object=OBJECT,hardware=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("stock",type=Path)
    parser.add_argument("paired",type=Path)
    parser.add_argument("--control",type=Path,action="append",default=[])
    args=parser.parse_args()
    stock=args.stock.read_bytes()
    receipt=verify(stock,args.paired.read_bytes())
    ref,_=image(stock)
    controls=[]
    for path in args.control:
        native=path.read_bytes()
        rows,_=image(native)
        require(set(rows)==set(ref),"source control exports changed")
        others=set(ref)-set(TARGETS)
        controls.append(dict(name=path.parent.name,sha256=digest(native),
            untouched_code_changes=sum(rows[n][0]!=ref[n][0] for n in others),
            untouched_registry_changes=sum(rows[n]!=ref[n] for n in others)))
    print(json.dumps({**receipt,"controls":controls},sort_keys=True,indent=2))


if __name__=="__main__":
    main()
