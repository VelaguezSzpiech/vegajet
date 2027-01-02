import json, struct, os, sys, collections, re
D="$MNT/e/models-test/deepseek-v4.1-flash-1214"
idx=json.load(open(f"{D}/model.safetensors.index.json"))
wm=idx["weight_map"]
print("tensors in index:", len(wm))
byshard=collections.defaultdict(list)
for k,v in wm.items(): byshard[v].append(k)
# completeness per shard
complete=set()
for s in sorted(byshard):
    p=f"{D}/{s}"
    if not os.path.exists(p): continue
    sz=os.path.getsize(p)
    with open(p,"rb") as f:
        n=struct.unpack("<Q",f.read(8))[0]
        h=json.loads(f.read(n))
    end=max(v["data_offsets"][1] for k,v in h.items() if k!="__metadata__")
    need=8+n+end
    ok = sz==need
    if ok: complete.add(s)
    # layers covered
    lays=sorted({int(m.group(1)) for k in byshard[s] for m in [re.match(r"layers\.(\d+)\.",k)] if m})
    other=sorted({k.split(".")[0] for k in byshard[s] if not k.startswith("layers.")})
    print(f"{s}: {sz}/{need} {'COMPLETE' if ok else 'PARTIAL %.1f%%'%(100*sz/need)} layers={lays[:3]}..{lays[-3:] if lays else ''} n={len(byshard[s])} other={other[:6]}")
# which layers are fully on complete shards
lay_sh=collections.defaultdict(set)
for k,v in wm.items():
    m=re.match(r"layers\.(\d+)\.",k)
    key=int(m.group(1)) if m else k.split(".")[0]
    lay_sh[key].add(v)
print("\nfully-on-disk blocks:")
for key in sorted(lay_sh, key=lambda x:(isinstance(x,str),str(x) if isinstance(x,str) else x)):
    full = lay_sh[key] <= complete
    print(f"  {key}: {'YES' if full else 'no '} shards={sorted(s[6:11] for s in lay_sh[key])}")
