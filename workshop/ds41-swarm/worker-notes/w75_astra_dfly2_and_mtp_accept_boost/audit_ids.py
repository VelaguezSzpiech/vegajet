#!/usr/bin/env python3
from pathlib import Path
import hashlib, struct
from tokenizers import Tokenizer
raw = Path('../w71_live/dspark_base.log').read_bytes()
assert b'30 prompt + 64 generated' in raw and b'dspark shortlist: off' in raw
text = raw[-240:-1]
h = hashlib.sha256(text).hexdigest()
assert h == 'dcd9f5c1bf011d2f749584648b09a6e43756779ec58ac9cda401966d35039eff'
print(len(text), h)
tok = Tokenizer.from_file('$MNT/e/models-test/deepseek-v4.1-flash-1214/tokenizer.json')
ids = tok.encode(text.decode(), add_special_tokens=False).ids
assert tok.decode(ids, skip_special_tokens=False).encode() == text
print('canonical BPE', len(ids), ids)
for path in ('../lanes/s0f-frspec-ds41-table/ds41_fr_spec_32k.bin', 'work/tests/data/dspark_shortlist_32k.bin'):
    data = Path(path).read_bytes()
    sl = set(struct.unpack_from('<32768I', data, 128)) if data.startswith(b'DSPK') else {int(x.split()[0]) for x in data.splitlines() if not x.startswith(b'#')}
    assert len(sl) == 32768 and max(sl) < 129280
    print(path, hashlib.sha256(data).hexdigest())
    print('misses (0-index, id, decoded)', [(i, v, tok.decode([v])) for i,v in enumerate(ids) if v not in sl])
    # DP on that token sequence: one free target token followed by at most K in-domain proposals per window.
    for K in (3,5):
        n = len(ids); cost = [0]*(n+1)
        for p in reversed(range(n)):
            j = p+1
            while j<n and j<=p+K and ids[j] in sl: j+=1
            cost[p]=1+min(cost[p+1:j+1])
        print('ideal windows',K,cost[0], 'max finite E', round(n/cost[0],3))
