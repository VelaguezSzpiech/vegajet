import json,os,sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from m5n_tok import Tekken
t=Tekken(os.environ.get("VJ_NANO_TOKENIZER","tekken.json"))
for l in open(sys.argv[1]):
    if 'VJ_M5N' in l:
        j=json.loads(l[l.index('{'):]);n=len(j['ids'])-1
        print(f"\n[{j['id']}] decode {j['decode_ms']/n:.3f} ms/token = {1000*n/j['decode_ms']:.1f} tok/s | prefill {j['prompt_tokens']} tok in {j['prefill_ms']:.1f} ms | k_hist {j['k_hist']} acc {j['accepted']}/{j['drafted']}")
        print(repr(t.decode(j['ids'])))
    elif not l.startswith('step'): print(l.strip())
