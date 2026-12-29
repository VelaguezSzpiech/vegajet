import json,sys
sys.path.insert(0,'/srv/dev-bulk/builds/m5n/wins/src/tools/m5n')
from m5n_tok import Tekken
t=Tekken("/srv/dev-bulk/builds/m5n/engine/work/tekken.json")
for l in open(sys.argv[1]):
    if 'VJ_M5N' in l:
        j=json.loads(l[l.index('{'):]);n=len(j['ids'])-1
        print(f"\n[{j['id']}] decode {j['decode_ms']/n:.3f} ms/token = {1000*n/j['decode_ms']:.1f} tok/s | prefill {j['prompt_tokens']} tok in {j['prefill_ms']:.1f} ms | k_hist {j['k_hist']} acc {j['accepted']}/{j['drafted']}")
        print(repr(t.decode(j['ids'])))
    elif not l.startswith('step'): print(l.strip())
