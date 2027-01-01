import gg,sys
from pathlib import Path
D=Path(sys.argv[1]);
for l in (0,1,5,9,13,17,21,25,29,33,37,41):
    with open(D/('weights%d.bin'%l),'wb') as f:
        for part in ('indexer.k_norm','indexer_compressor_value','indexer_compressor_gate','indexer_compressor_ape','indexer_compressor_norm'):
            name=f'blk.{l}.{part}.weight'; dims,typ,off,n=gg.T[name];assert typ=='F32'; f.write(gg.read(off,n))
