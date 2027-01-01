"""Read-only local audit. Reads GGUF headers and archived logs, never GPU devices."""
import csv, math, re, struct
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
root = Path(__file__).resolve().parents[2]
bulk = Path('/srv/dev-bulk/builds/hy41/cert-1229-1229')
install = Path('/srv/dev/opt/vegajet-hy41/hy41-brakefix-v3')
GiB = 2**30

def tensors(path):
    with path.open('rb') as f:
        def read(fmt):
            return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))
        def string():
            return f.read(read('Q')[0]).decode()
        def skip(t, n=1):
            if t==8:
                for _ in range(n):
                    f.seek(read('Q')[0],1)
            elif t==9:
                for _ in range(n):
                    skip(*read('IQ'))
            else:
                f.seek(n*[1,1,2,2,4,4,4,1,0,0,8,8,8][t],1)
        magic,version,count,meta=read('4sIQQ')
        assert magic==b'GGUF' and version==3
        alignment=32
        for _ in range(meta):
            key=string()
            t=read('I')[0]
            if key=='general.alignment':
                assert t==4
                alignment=read('I')[0]
            else:
                skip(t)
        rows=[]
        for _ in range(count):
            name=string()
            shape=read('Q'*read('I')[0])
            typ,offset=read('IQ')
            rows.append((offset,name,shape,typ))
        rows.sort()
        size=path.stat().st_size-((f.tell()+alignment-1)//alignment)*alignment
        for (off,name,shape,typ),end in zip(rows,[r[0] for r in rows[1:]]+[size]):
            assert end>off
            yield name,shape,typ,end-off

def main():
    sizes,params,types=Counter(),Counter(),Counter()
    files=sorted((install/'weights').glob('*.gguf'))
    assert len(files)==2
    for path in files:
        for name,shape,typ,size in tensors(path):
            kind='expert' if '_exps' in name else 'engram' if 'engram' in name or name=='per_layer_token_embd.weight' else 'other'
            sizes[kind]+=size
            params[kind]+=math.prod(shape)
            if kind=='expert':
                types[typ]+=1
            if size>4*GiB:
                print(name,shape,round(size/GiB,3))
    print('expert GGML type IDs and tensor counts',types)
    for k in sizes:
        print(k,params[k],round(sizes[k]/GiB,4),'GiB incl. alignment')
    for bits in (3,4):
        for extra in (0,16/128):
            new=params['expert']*(bits+extra)/8/GiB
            print(bits+extra,'bpw expert GiB',round(new,3),'saving MiB/card if evenly split',round((sizes['expert']/GiB-new)*1024/3,1))
    with (bulk/"slots/admission/sweep.csv").open() as f:
        row=next(r for r in csv.DictReader(f) if r["active_slots"]=="4" and r["context_per_slot"]=="262144" and r["prefix_shared_pct"]=="0")
    saving=int(row["replicated_pack_B"])*4*(2376-1608)/2376
    print("Q5 saving MiB/rank, % slot state, remaining margin MiB",(saving/2**20,100*saving/(4*int(row["state_B"])),(int(row["replicated_r0_margin_B"])+saving)/2**20))
    with (root/"mri/1227/decode-short/mri_4_tokens.csv").open() as f:
        parts=Counter()
        for r in csv.DictReader(f):
            if r["case"]=="code_drafts" and r["card"]=="0":
                parts[r["part"]]+=float(r["us_with_stamp"])
        print("historical code_drafts four-row card0 stamped us",[(k,round(v)) for k,v in parts.most_common()])
    for w in (2,4):
        log=(bulk/f'slothttp{w}a1/server.log').read_text()
        print(re.search('PRIVATE_MODE.*',log)[0])
        times=defaultdict(list)
        for n,a,b in re.findall(r'STEP epoch=\d+ count=(\d+) begin_ns=(\d+) end_ns=(\d+)',log):
            times[int(n)].append((int(b)-int(a))/1e6)
        for n,x in sorted(times.items()):
            print(n,len(x),'steps, median ms',round(median(x),3))
        print('full native step sum ms',round(sum(times[w]),3))
    lines=(bulk/'sprint-1229/server_power175_v3.log').read_text().splitlines()
    rows=[dict(re.findall(r'(\w+_us)=([\d.]+)',l)) for l in lines if l.startswith('PREINTERVAL ')]
    print(len(rows),'prefill intervals')
    for k in ['breathe_us','wall_us','fence_us']:
        print(k,median(float(r[k]) for r in rows))
    print('prefill sleep share %',round(100*sum(float(r['breathe_us']) for r in rows)/sum(float(r['wall_us']) for r in rows),2))
    for n in (4,8,12,16):
        print('uniform independent rows',n,'expected union',round(512*(1-(1-16/512)**n),2))
    for d in ['decode-short','decode-long']:
        with (root/'mri/1227'/d/'mri_experts.csv').open() as f:
            rates=defaultdict(list)
            for r in csv.DictReader(f):
                for part in ('gate_up','down'):
                    rates[r[part+'_format'],part].append(float(r[part+'_GBs']))
            for k,x in sorted(rates.items()):
                print(d,*k,len(x),min(x),max(x))
if __name__=='__main__':
    main()
