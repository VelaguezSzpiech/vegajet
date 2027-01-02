"""pad.py   router alone (as in iso.py) with its rows 64 bytes further apart: only the argument stride changes. And the joined launch of way 31 (router+rd+sh_gu) with the same change, with and without the long waves first."""
import iso,run,struct,sys
V=dict(model={},l1l2=dict(l1_plain=1,l2_shift=2,l2_hash=0),l1l2_long_first=dict(l1_plain=1,l2_shift=2,l2_hash=0,skew=1),long_first=dict(skew=1))
def show(n,b,g): v=iso.sim(b,g,V); print('%-44s'%n,' '.join('%s %.0f'%(k,x['us']) for k,x in zip(V,v)),flush=True)
if __name__=='__main__':
    for K in (24,12,6): show('router %d pieces, rows 12416 bytes apart'%K,*iso.args(0,K,12416))
    for N,f in ((128,'../trace128/lists/rows128all.txt'),(64,'../trace/lists/bundle.txt')):
        for key,(k,ka,n) in run.pick(f).items():
            if key[0]!='router+rd+sh_gu': continue
            b=bytearray(bytes.fromhex(ka)); g=int(key[1]); show('joined %d rows as today'%N,bytes(b),g)
            for i in range(4):
                if struct.unpack_from('<I',b,152+4*i)[0]==12288: struct.pack_into('<I',b,152+4*i,12416); print('  matrix',i,'stride 12288 -> 12416')
            show('joined %d rows, router rows 12416 apart'%N,bytes(b),g); break
