# SPDX-License-Identifier: AGPL-3.0-only
import sys
from pathlib import Path
import tempfile
import torch
from ram_t1_weights import Weights, hashes, features, BLOCK

root = Path(__file__).parent/'data'
gold = bytearray((root/'engram_real_shard_golden.dat').read_bytes())
ids = hashes([1000,2000,1000,2000],root/'engram_hash_tables.bin')
assert ids.flatten().tolist()==torch.frombuffer(gold,dtype=torch.int32,count=192,offset=60).tolist()
if len(sys.argv)>2:
    val = torch.stack([features(sys.argv[2],ids,i) for i in (1,14)],dim=1)
    expected = torch.frombuffer(gold,dtype=torch.bfloat16,offset=60+192*4)
    print('MEASURED Engram golden match', (expected==val.bfloat16().flatten()).sum().item(), '/',expected.numel())
    assert torch.equal(expected,val.bfloat16().flatten())
with tempfile.TemporaryDirectory() as d:
    try:
        Weights(d,sys.argv[1])
        raise AssertionError('missing marker')
    except ValueError as e:
        assert 'VERIFIED' in str(e)
    w = Weights.__new__(Weights)
    import ctypes as C
    w.decode = C.CDLL(str(Path(sys.argv[1]).resolve())).t1_decode
    w.decode.argtypes = [C.c_int,C.c_void_p,C.c_void_p,C.c_int64,C.c_int64,C.c_int64]
    path = Path(d)/'rows'
    for t,(block,size) in BLOCK.items():
        w.table = {'x':(path,(2,256),t,4)}
        path.write_bytes(bytes(4+512//block*size))
        assert not w.read('x',1,1).count_nonzero()
print('PASS')
