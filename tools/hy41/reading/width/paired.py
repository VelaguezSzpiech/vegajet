#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Pure D04 trajectory checks. No launch, authorization, telemetry or grading.

The k4 collector must keep rejecting the one-slot gate. These checks are
specific to the two private fixed-width hosts and require their own pins and
a supervised collector before any hardware result could be used.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import struct
import sys

HY=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(HY/"campaign"),str(HY/"determinism")]
from cases import fingerprint
from compare import read_trace, require
import proposals

SKIPPED=0xfffffffe
ONE=0x3f800000
VOCAB=120832
MODES=("fixed2","fixed2gate")
ROUTES=("dfly","stock","indexed")
SCALARS=("q","hit","len","append","rebuild","resume","fallback","chain","bytes",
         "states","edges","update_ns","query_ns")
ARM_SHA="d5b6b2f3808754feca21fb40aa0dc57030a6b501f46aa569d459b614764a8bb6"


def number(s:str)->int:
    require(re.fullmatch(r"0|[1-9][0-9]{0,18}",s),"noncanonical width integer")
    return int(s)


def nano(s:str)->int:
    m=re.fullmatch(r"(0|[1-9][0-9]{0,14})\.([0-9]{3})",s)
    require(m,"noncanonical verification time")
    return int(m[1])*1000+int(m[2])


@dataclass(frozen=True)
class Packet:
    pos:int
    computed:int
    values:tuple[tuple[int,int],...]


@dataclass(frozen=True)
class Width:
    name:str
    mode:str
    route:str
    packets:tuple[Packet,...]
    stats:dict[str,int]
    counts:tuple[int,...]
    commits:tuple[int,...]
    verify_ns:tuple[int,...]
    digest:str


def packet(line:str,case:str,mode:str)->Packet:
    fields=line.split(" ")
    require(len(fields)==12 and fields[:3]==["HY41WIDTH_SLOT","0",case] and
            fields[5]=="2","invalid width slot record")
    pos,computed=map(number,fields[3:5])
    require(pos>0 and 1<=computed<=3,"invalid position or slot count")
    pairs=[]
    for i in range(3):
        value=number(fields[6+2*i])
        raw=fields[7+2*i]
        require(re.fullmatch(r"[a-f0-9]{8}",raw),"noncanonical FP32 confidence")
        bits=int(raw,16)
        if i<computed:
            # Positive zero through one, inclusive. Confidence is a sigmoid.
            require(value<VOCAB and bits<=ONE,"invalid observed draft")
        else:
            require(value==SKIPPED and bits==0,"wrong skipped-slot marker or confidence")
        pairs.append((value,bits))
    if mode=="fixed2":
        require(computed==3,"fixed2 control omitted slots")
    else:
        expected=1 if pairs[0][1]!=ONE else (2 if pairs[1][1]!=ONE else 3)
        require(computed==expected,"illegal saturated confidence path")
    return Packet(pos,computed,tuple(pairs))


def decode(lines:list[str],case:str,mode:str,route:str)->Width:
    require(lines and mode in MODES and route in ROUTES,"unknown width profile")
    summary=lines[-1].split(" ")
    keys=(*SCALARS,"rounds","commits","verify_us")
    require(len(summary)==5+len(keys) and summary[:5]==["HY41WIDTH","0",case,mode,route],
            "wrong profile, case or receipt size")
    packets=tuple(packet(s,case,mode) for s in lines[:-1])
    require(all(a.pos<b.pos for a,b in zip(packets,packets[1:])),"unordered draft anchors")
    fields={}
    for f,k in zip(summary[5:],keys,strict=True):
        name,eq,s=f.partition("=")
        require(eq and name==k,"misordered width statistics")
        if k in SCALARS:
            fields[k]=number(s)
        else:
            values=s.split(",")
            require(len(values)==4,"expected four width bins")
            fields[k]=tuple(map(nano if k=="verify_us" else number,values))
    digest=hashlib.sha256(("\n".join(lines)+"\n").encode()).hexdigest()
    return Width(case,mode,route,packets,{k:fields[k] for k in SCALARS},fields["rounds"],
                 fields["commits"],fields["verify_us"],digest)


def records(log:str,names:list[str],mode:str,route:str)->dict[str,Width]:
    """Bind the complete native packet sequence to its END and ROWS markers."""
    lines=log.splitlines()
    result={}
    found=0
    for i,line in enumerate(lines):
        if not line.startswith("HY41V2 END "):
            continue
        m=re.fullmatch(r"HY41V2 END case=(ask-[0-9a-f]{12}) count=[0-9]+ reason=length "
                       r"offered=[0-9]+ taken=[0-9]+",line)
        require(m and m[1] not in result,"unregistered or duplicate completed case")
        case=m[1]
        j=i+1
        while j<len(lines) and lines[j].startswith("HY41WIDTH"):
            j+=1
        require(j<len(lines) and lines[j].startswith("ROWS entry 0 ") and
                f" case {case}: " in lines[j],"width records out of position")
        result[case]=decode(lines[i+1:j],case,mode,route)
        found+=j-i-1
    require(names and list(result)==names and log.count("HY41WIDTH")==found,
            "missing or misplaced width packets")
    return result


def scalar_copy(words:bytes,count:int)->tuple[int|None,int]:
    """Latest longest suffix using aligned byte searches independent of D01."""
    end=4*count
    for length in range(min(count-1,16),4,-1):
        tail=words[end-length*4:end]
        bound=end-4
        while (at:=words.rfind(tail,0,bound))>=0:
            if at%4==0:
                return struct.unpack_from("<I",words,at+len(tail))[0],length
            bound=at+len(tail)-1
    return None,0


@dataclass(frozen=True)
class Trajectory:
    widths:tuple[int,...]
    accepts:tuple[int,...]
    slots:tuple[int,...]
    copy_rounds:int
    copy_taken:int
    proposed:int
    taken:int
    # Position, source, offered ID or None, accepted length excluding anchor.
    steps:tuple[tuple[int,str,int|None,int],...]


def trajectory(w:Width,prompt:tuple[int,...],ids:tuple[int,...],ctx:int,drafts:bool,*,
               teacher_forced:bool=False)->Trajectory:
    """Reconstruct every fixed-length pass from the committed target output."""
    n=len(prompt)
    require(type(drafts) is bool and type(ctx) is int and ctx in (262144,524288,1048576) and
            n>0 and len(ids)>1 and n+len(ids)<=ctx,"incompatible width input")
    history=prompt+ids
    require(all(type(x) is int and 0<=x<VOCAB for x in history),"invalid token ID")
    if teacher_forced:
        # A historical tool span contains four end markers. They are legal
        # in a CPU replay of a teacher-forced matrix, never on a live turn.
        require(w.name.startswith("cpu-") and w.route=="dfly" and
                not any(w.verify_ns),"teacher forcing requires an untimed CPU fixture")
    else:
        require(not {120000,120025}.intersection(ids),"stop ID in fixed-length turn")
    words=struct.pack(f"<{len(history)}I",*history) if drafts and w.route!="dfly" else b""
    actions=[]
    widths=[0]*4
    accepted=[0]*4
    commits=[0]*4
    slots=[0]*3
    queries=copies=right=lengths=at=0
    pos=n
    last=len(history)-1
    while pos<last:
        source="raw"
        token=None
        # The pinned arm enables +slice, the packed far cache and a ring
        # with kMaxDrafts=7 reserved even for the three-slot draft.
        if drafts and last-pos>=2 and pos not in (63,2047):
            if w.route!="dfly":
                queries+=1
                token,length=scalar_copy(words,pos+1)
                if token is not None:
                    source="copy"
                    lengths+=length
                    copies+=1
            if token is None and pos+7<=ctx:
                require(at<len(w.packets) and w.packets[at].pos==pos,"missing neural draft anchor")
                p=w.packets[at]
                token=p.values[0][0]
                source="dfly"
                slots[p.computed-1]+=1
                at+=1
        offered=int(token is not None)
        good=int(token==history[pos+1])
        widths[offered]+=1
        accepted[good]+=1
        commits[offered]+=1+good
        right+=int(source=="copy" and good)
        actions.append((pos,source,token,good))
        pos+=1+good
    require(at==len(w.packets) and pos==last,"unused draft anchor or illegal tail")
    require(tuple(widths)==w.counts and tuple(commits)==w.commits,
            "width or commit bins do not replay")
    expected={"q":queries,"hit":copies,"len":lengths,"append":0,"rebuild":0,"resume":0,
              "states":0,"edges":0}
    indexed=w.route=="indexed" and n>=60000 and len(ids)-1>=64
    expected["fallback"]=queries if w.route=="indexed" and not indexed else 0
    require(all(w.stats[k]==v for k,v in expected.items()),"copy path counters disagree")
    require(w.stats["chain"]<=queries and
            ((indexed and queries and w.stats["bytes"]>=4*(65536+n)) or
             ((not indexed or not queries) and w.stats["bytes"]==w.stats["chain"]==0)),
            "inconsistent copy-index storage")
    require(queries or w.stats["query_ns"]==0,"copy time without query")
    return Trajectory(tuple(widths),tuple(accepted),tuple(slots),copies,right,
                      widths[1],accepted[1],tuple(actions))


def paired(left:Width,right:Width,prompt:tuple[int,...],ids:tuple[int,...],ctx:int,drafts:bool,*,
           teacher_forced:bool=False):
    require((left.mode,right.mode)==MODES and left.route==right.route,
            "expected fixed2 and fixed2gate on the same route")
    before=trajectory(left,prompt,ids,ctx,drafts,teacher_forced=teacher_forced)
    after=trajectory(right,prompt,ids,ctx,drafts,teacher_forced=teacher_forced)
    require(before.steps==after.steps and left.counts==right.counts and left.commits==right.commits,
            "different target work or proposal IDs")
    for a,b in zip(left.packets,right.packets,strict=True):
        require(a.pos==b.pos and a.values[:b.computed]==b.values[:b.computed],
                "different computed ID or FP32 confidence")
    wasted=sum((i+1)*v for i,v in enumerate(left.counts))-sum(left.commits)
    return dict(paired_neural_steps=len(left.packets),full_slots=3*len(left.packets),
                gated_slots=sum(p.computed for p in right.packets),
                saturated_multi_slot=sum(p.computed>1 for p in right.packets),
                target_rounds=len(before.steps),wasted_target_rows=wasted,
                copy_rounds=before.copy_rounds,copy_taken=before.copy_taken,
                proposals=before.proposed,accepted=before.taken)


def crosscheck(w:Width,path:Trajectory,trace:dict,counter:dict,arm:str):
    """Check independent native summaries without changing the adaptive k4 validator."""
    require(hashlib.sha256((arm+"\n").encode()).hexdigest()==ARM_SHA,"wrong width arm")
    require(counter["arm"]==arm and counter["case"]==w.name,"wrong native counter identity")
    end=trace["end"]
    count=end["count"]-1
    passes=len(path.steps)
    require(passes and count==sum(w.commits) and end["offered"]==path.proposed and
            end["taken"]==path.taken and end["reason"]=="length","native END disagreement")
    require(counter["rows"]==[count,passes,path.proposed,path.taken] and
            counter["spec"]==[count,passes,*path.widths,*path.accepts],"ROWS/SPEC disagreement")
    require(counter["copy_rounds"]==counter["copy_offered"]==path.copy_rounds and
            counter["rounds"]==passes and counter["copy_taken"]==path.copy_taken,"COPY disagreement")
    positions=counter.get("positions",[])
    require(counter["slots"]==list(path.slots) and counter.get("steps",0)==len(w.packets)
            and len(set(positions))==len(positions)==min(5,len(w.packets))
            and set(positions)<={p.pos for p in w.packets},"SKIP or long DRAFT disagreement")
    require(all(bool(n)==bool(ns) for n,ns in zip(w.counts,w.verify_ns,strict=True)),
            "absent or spurious measured verification time")


def check_time(log:str,widths:dict[str,Width]):
    """Bind the untagged mean verification line to its preceding COPY record."""
    split=re.compile(r"MEASURED SPEC split, mean us a round: ([0-9]+) = draft step on the cards "
                     r"([0-9]+) \+ host before the draft ([0-9]+) \+ verify pass ([0-9]+) "
                     r"\(of it before its first launch ([0-9]+)\) \+ host in between (-?[0-9]+)")
    seen=[]
    prev=""
    for line in log.splitlines():
        if line.startswith("MEASURED SPEC split"):
            copy=proposals.COPY.fullmatch(prev)
            m=split.fullmatch(line)
            require(copy and copy[2] in widths and m,"unbound mean verification time")
            case=copy[2]
            row=widths[case]
            passes=sum(row.counts)
            total,device,host,verify,first,tail=map(int,m.groups())
            # Native split is rounded to microseconds. The four bins
            # independently round sums to the nearest nanosecond.
            require(0<verify<=total and first<=verify and abs(total-device-host-verify-tail)<=2 and
                    passes>0 and abs(sum(row.verify_ns)-1000*passes*verify)<=500*passes+2,
                    "verification time disagrees with native split")
            seen.append(case)
        prev=line
    require(seen==list(widths) and log.count("MEASURED SPEC split")==len(seen),
            "missing or extra mean verification records")


def native(log:str,mode:str,route:str,arm:str,inputs:dict[str,tuple[tuple[int,...],str,bool,int]]):
    """In-memory cross-check for the dedicated host. Inputs are independent request IDs and budgets."""
    trace=read_trace(log.splitlines(True))
    require(list(trace)==list(inputs),"unexpected or missing width turn")
    width=records(log,list(trace),mode,route)
    counters=proposals.parse(log)
    require(list(counters)==list(trace),"partial proposal counters")
    check_time(log,width)
    result={}
    for key,t in trace.items():
        prompt,digest,drafts,budget=inputs[key]
        b=t["begin"]
        require(fingerprint(prompt)==(digest,b["input"]) and len(prompt)==b["prompt"] and
                b["budget"]==t["end"]["count"]==budget and b["drafts"]==int(drafts)
                and b["cache"]=="off" and b["source"]=="miss" and b["reused"]==0
                and b["reset"]==b["detail"]==1 and b["kv"]==(8 if b["context"]==262144 else 5)
                and bool(t["reader"])==(len(prompt)>=512),"wrong width request")
        ids=tuple(row["id"] for row in t["rows"])
        path=trajectory(width[key],prompt,ids,b["context"],drafts)
        crosscheck(width[key],path,t,counters[key],arm)
        result[key]=(width[key],t,ids)
    return result


def exact_targets(raw:dict,left:dict,right:dict):
    """Require every committed rank, tile and selection on the common target."""
    for candidate in (left,right):
        require(raw["begin"]["drafts"]==0 and candidate["begin"]["drafts"]==1 and
                dict(raw["begin"],drafts=1)==candidate["begin"],"misaligned raw and draft controls")
        for field in ("rows","reader","tiles","selections"):
            require(raw[field]==candidate[field],"different target "+field)
        require(raw["end"]["reason"]==candidate["end"]["reason"]=="length" and
                raw["end"]["count"]==candidate["end"]["count"],"different terminal result")
    require(left["end"]==right["end"],"different offered or accepted counts")
