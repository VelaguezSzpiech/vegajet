import json, collections, re, sys
D = "/srv/dev-bulk/builds/vj-ds41-1214"
schema = json.load(open(f"{D}/real_schema.json"))
print("keys:", list(schema.keys())[:10])
print("n_tensors:", schema["n_tensors"])
ts = schema["tensors"]
print("tensors type:", type(ts).__name__, "len:", len(ts))
# show a few entries
for k in list(ts)[:3]:
    print(k, ts[k])

def show_layer(L):
    pre = f"layers.{L}."
    keys = sorted(k for k in ts if k.startswith(pre))
    print(f"\n--- layers.{L}: {len(keys)} tensors")
    for k in keys:
        e = ts[k]
        print(f"  {k[len(pre):]:55s} {e['dtype']:9s} {e['shape']} {e.get('shard','')}")

for L in [0, 2, 3, 6, 8, 9]:
    # only non-expert tensors + expert samples
    pre = f"layers.{L}."
    keys = sorted(k for k in ts if k.startswith(pre) and ".experts." not in k)
    print(f"\n--- layers.{L} NON-EXPERT: {len(keys)} tensors")
    for k in keys:
        e = ts[k]
        print(f"  {k[len(pre):]:55s} {e['dtype']:9s} {e['shape']}")
    exp = sorted(k for k in ts if k.startswith(f"{pre}ffn.experts."))
    ex_ids = sorted({k.split('.')[4] for k in exp})
    print(f"  experts ids: n={len(ex_ids)} first={ex_ids[:3]} last={ex_ids[-3:]}")
    if ex_ids:
        e0 = ex_ids[0]
        for k in sorted(k for k in exp if k.startswith(f"{pre}ffn.experts.{e0}.")):
            e = ts[k]
            print(f"  {k[len(pre):]:55s} {e['dtype']:9s} {e['shape']}")

for p in ["embed", "norm", "head", "hc_head", "mtp.0.", "mtp.1.", "mtp.2."]:
    keys = sorted(k for k in ts if k.startswith(p))
    if not keys:
        print(f"\n--- {p}: NONE")
        continue
    print(f"\n--- {p}: {len(keys)} tensors")
    for k in keys:
        if ".experts." in k and k.split(".")[4] not in {k for kk in []}:
            # only first expert group shown
            m = re.match(r"(.*\.experts\.)(\d+)(\..*)", k)
            if m and m.group(2) != "0":
                continue
        e = ts[k]
        print(f"  {k:65s} {e['dtype']:9s} {e['shape']}")
