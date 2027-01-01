"""Read-only validation of the 4-turn live Pi job and sidecar, no device access."""
import json, math, re, sys
from pathlib import Path
from statistics import median
W=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(W.parents[1]/'src/tools/m5n'))
import swarm_score

def check(raw,samples):
    out={}; errors=[]
    def expect(cond,err):
        if not cond: errors.append(err)
    jobs=[json.JSONDecoder().raw_decode(raw[m.start():])[0]['job']
          for m in re.finditer(r'(?m)^\{\s*"job"\s*:',raw)]
    expect(jobs and all((j['cards'],j['mask'],j['power_cap'],j['mclk_mhz'])==([0,1,2],7,175,1140) for j in jobs),'lease')
    expect(sorted(map(int,re.findall(r'private copy lane (\d+) rows 249984',raw)))==list(range(10)),'private prefix lanes')
    expect('Checked 175 W, 1140 MHz, 0 UE, 0 DE' in raw,'telemetry not certified')
    expect(re.search(r'cards released .*?3 queues, \d+ blocks, 0 errors',raw),'release')
    p=re.findall(r'thermal pause_ms=([\d.]+) peak_j=([\d.]+)',raw)
    expect(p and all(float(t)==0 and float(j)<88 for t,j in p),'engine pause or peak')
    expect(samples,'missing samples')
    prev=None
    for s,v,t,c in samples:
        expect(prev is None or s>prev,'sample timestamps')
        prev=s
        expect(len(v)==len(c)==3 and set(t)=={'0c','45','48'},'cards')
        expect(all(0<x<=30.2 for x in v) and all(0<j<88 and 0<m<71 for j,m in t.values()),'hardware limit')
    out['telemetry']=dict(samples=len(samples),duration_s=samples[-1][0]-samples[0][0],vram_GiB=max(max(v) for _,v,_,_ in samples),
        junction=max([float(j) for _,j in p]+[j for _,_,t,_ in samples for j,m in t.values()]),
        HBM=max(m for _,_,t,_ in samples for j,m in t.values()),pause_ms=sum(float(t) for t,_ in p))
    starts=list(re.finditer(r'(?m)^BEGIN (\d+) (\d+)$',raw))
    expect([m.groups() for m in starts]==[('10','1'),('10','2'),('10','3'),('9','4')],'cohort markers')
    seen=set(); elapsed=0
    for turn,mark in enumerate(starts,1):
        block=raw[mark.end():starts[turn].start() if turn<len(starts) else len(raw)]
        n=10 if turn!=4 else 9
        def read(tag):
            return [json.JSONDecoder().raw_decode(block[m.end():])[0] for m in re.finditer(tag+' ',block)]
        clients=read('CLIENT')
        rows=read('NANO_METRICS')
        expect(len(clients)==10 and sorted(c['i'] for c in clients)==list(range(n))+([10] if n==9 else []),f'T{turn} client set')
        expect(all(c['rc']==0 and c['turn']==turn for c in clients),f'T{turn} client failure')
        expect(re.search(rf'END {n} {turn} wall [\d.]+ client_pass {n}\b',block),f'T{turn} end or count')
        expect(len(rows)==10 and {r['lane'] for r in rows}==set(range(10)),f'T{turn} lanes')
        marker=block.find(f'active decode lanes {n}\n')
        for r in rows:
            h=r['k_hist']; s=r['steps_by_rows']
            expect(r['id'] not in seen,'duplicate request')
            seen.add(r['id'])
            expect(r['lanes']==10 and r['chunk']==32 and 0<=r['cached']<=r['prompt'] and r['generated']+r['prompt']<=250880,f'T{turn} context')
            expect(r['done_ns']>r['sent_ns']>0 and all(math.isfinite(r[k]) and r[k]>=0 for k in ('prefill_ms','decode_ms')),f'T{turn} timing')
            expect(0<=r['visible']<=r['generated'] and 0<r['generated']<=(844 if turn==3 else 256),f'T{turn} output')
            expect(len(h)==4 and h[3]==0 and len(s)==30 and all(type(x)==int and x>=0 for x in h+s)
                and sum(h)==sum(s) and r['drafted']==h[1]+2*h[2] and 0<=r['accepted']<=r['drafted']
                and sum(h)+r['accepted']==r['generated']-1,f'T{turn} step counters')
        overlap=(min(r['done_ns'] for r in rows)-max(r['sent_ns'] for r in rows))/1e6
        elapsed+=(max(r['done_ns'] for r in rows)-min(r['sent_ns'] for r in rows))/1e9
        expect(overlap>0,f'T{turn} non-overlap')
        chats=[r for r in rows if r['prompt']>=250000]
        expect(len(chats)==n and all(r['cached']>=249984 for r in chats),f'T{turn} cached prefix')
        # peak_active may survive the transition if the first prompt is fully
        # cached. Independently prove simultaneity from exact row accounting.
        # Each step of width m consumes m physical rows, and contributes at
        # most one step per lane. At most k simultaneous chats would require
        # at least ceil(chat_step_count[m]/k) steps of that width. Include the
        # reader's rows and per-lane counts but never count it as a chat.
        total_rows=sum(sum(r['k_hist'])+r['drafted'] for r in rows)
        def min_rows(cap):
            return sum(m*max(max(v),math.ceil(sum(c)/cap))
                       for m,(v,c) in enumerate(zip(zip(*(r['steps_by_rows'] for r in rows)),
                                                      zip(*(r['steps_by_rows'] for r in chats))),1))
        expect(min_rows(n)<=total_rows,f'T{turn} impossible row counts')
        proof=min_rows(n-1)-total_rows
        out[f'parallel{turn}']=dict(peak_marker=marker>=0,excluded_rows=proof)
        expect(marker>=0 or proof>0,f'T{turn} peak concurrency')
        if turn<=2:
            result=swarm_score.score(rows)
            result['visible_lanes']=sum(r['visible']>0 for r in rows)
            result['prompt_range']=[min(r['prompt'] for r in rows),max(r['prompt'] for r in rows)]
            out[f'turn{turn}']=result
            expect(swarm_score.cohort(raw.splitlines(),1+10*(turn-1),True)==rows,'cohort selection')
            if turn==1: longest=max(r['prompt'] for r in rows)
            else:
                expect(min(r['prompt'] for r in rows)>longest,'no second turn')
                expect(result['read_ms']<=180,'second turn read')
        if turn==3:
            hits=sum(c['recall']==[True]*3 and c['chars']>0 for c in clients)
            expect(hits==10 and all(r['visible']>0 and r['prompt']==250034 for r in rows),'strict recall')
            out['recall']=dict(perfect_lanes=hits,request_overlap_ms=overlap)
        if turn==4:
            reader,=[r for r in rows if r['prompt']<250000]
            expect(reader['prompt']==32857 and reader['cached']==0 and reader['prefill_ms']>0,'32K read')
            delay=(reader['sent_ns']-max(r['sent_ns'] for r in chats))/1e6
            expect(delay>0 and block.find('INTERLEAVE True all_wall')>block.find('END 9 4 wall')>=0,'reader order')
            start=block.find(f"stream prefill start lane {reader['lane']} rows 32857")
            expect((0<=marker<start or (marker<0 and proof>0)) and 0<=start<block.find('NANO_METRICS '),'read did not start during nine-way decode')
            out['interleave']=dict(read_ms=reader['prefill_ms'],pipe_ms=(reader['done_ns']-reader['sent_ns'])/1e6,after_last_chat_ms=delay,request_overlap_ms=overlap,
                median_chat_tps=median((r['generated']-1)*1000/r['decode_ms'] for r in chats))
    expect(out['telemetry']['duration_s']>=elapsed,'undersized telemetry evidence')
    expect(len(seen)==raw.count('NANO_METRICS ')==raw.count('CLIENT ')==40,'expected 40 requests')
    return out,sorted(set(errors))

if __name__=='__main__':
    log=Path(sys.argv[1]) if len(sys.argv)>1 else W/'live/final.log'
    side=Path(sys.argv[2]) if len(sys.argv)>2 else log.with_suffix('.jsonl')
    out,errors=check(log.read_text(),list(map(json.loads,side.read_text().splitlines())))
    print(json.dumps(out,indent=2,allow_nan=False))
    if errors: sys.exit('FAIL '+str(errors))
    print('PASS')
