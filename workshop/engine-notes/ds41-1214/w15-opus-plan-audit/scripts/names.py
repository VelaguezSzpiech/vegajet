import json, struct, re, collections
D="$MNT/e/models-test/deepseek-v4.1-flash-1214"
wm=json.load(open(f"{D}/model.safetensors.index.json"))["weight_map"]
def hdr(s):
    with open(f"{D}/{s}","rb") as f:
        n=struct.unpack("<Q",f.read(8))[0]; return json.loads(f.read(n))
H={}
for s in ["model-00002-of-00048.safetensors","model-00003-of-00048.safetensors","model-00004-of-00048.safetensors","model-00005-of-00048.safetensors","model-00006-of-00048.safetensors","model-00011-of-00048.safetensors"]:
    H.update(hdr(s))
def show(L):
    print(f"--- layer {L}")
    for k in sorted(wm):
        if k.startswith(f"layers.{L}.") and ".experts." not in k:
            h=H.get(k); print("  ",k, (h["dtype"],h["shape"]) if h else "(not on disk) "+wm[k])
    ex=[k for k in wm if k.startswith(f"layers.{L}.ffn.experts.0.")]
    for k in sorted(ex): h=H.get(k); print("  ",k,(h["dtype"],h["shape"]) if h else "")
for L in [0,1,2,3,8]: show(L)
for p in ["embed","head","norm","hc_head","mtp.0"]:
    ks=sorted(k for k in wm if k.startswith(p) and ".experts." not in k)
    print(f"--- {p}: {len(ks)}"); [print("  ",k, H[k]["dtype"] if k in H else "", H[k]["shape"] if k in H else wm[k]) for k in ks[:60]]
print("mtp prefixes:", sorted({".".join(k.split(".")[:2]) for k in wm if k.startswith("mtp")}))
print("mtp.0 expert count:", len({k.split(".")[4] for k in wm if k.startswith("mtp.0.ffn.experts.")}))
print("top-level prefixes:", sorted({k.split(".")[0] for k in wm}))
