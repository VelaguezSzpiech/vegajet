import json, re, collections
S = json.load(open("/srv/dev-bulk/builds/vj-ds41-1214/real_schema.json"))["tensors"]
def names(pre): return sorted(k for k in S if k.startswith(pre))
for L in [20, 24, 25, 37]:
    ks = [k for k in names(f"layers.{L}.") if ".experts." not in k]
    print(f"L{L}: {len(ks)} nonexpert; compressor={[k for k in ks if 'compressor' in k]}; indexer={[k for k in ks if 'indexer' in k]}")
print("\nengram names:", [k for k in S if ".engram." in k][:30])
print("n engram:", len([k for k in S if ".engram." in k]))
for k in [k for k in S if ".engram." in k][:20]:
    print(" ", k, S[k]["dtype"], S[k]["shape"], S[k]["shard"])
print("\nmtp.0 vs layers.3 nonexpert delta:")
a = {k[len("layers.3."):] for k in names("layers.3.") if ".experts." not in k}
b = {k[len("mtp.0."):] for k in names("mtp.0.") if ".experts." not in k}
print(" only L3:", sorted(a-b))
print(" only mtp0:", sorted(b-a))
print("\nmtp nonexpert key counts:")
for i in range(3):
    ks = [k for k in names(f"mtp.{i}.") if ".experts." not in k]
    print(i, len(ks))
print("\nshared top-level:", [k for k in S if not k.startswith(("layers.","mtp.","vision.","aligner."))][:60])
