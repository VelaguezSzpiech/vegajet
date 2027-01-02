# SPDX-License-Identifier: AGPL-3.0-only
"""Symbolic equality of fragment trees and bounds for generated draft reductions."""
def reduce_tree(x):
    for stride in (128,64,32,16):
        x=[(x[i],x[i+stride]) for i in range(stride)]
    return x

for q in (True,False):
    rows,cols=(512,192) if q else (256,512)
    for h in (10,11):
        for g in range(h*rows//16):
            logical=[(i+64*(g&3))&255 for i in range(256)]
            assert len(set(logical))==256
            assert all((g*16+t%16)//rows==g//(rows//16) for t in logical)
            fragments=[]
            for t in range(256):
                row=g*16+t%16
                indices=tuple(range(t//16,cols//8,16)); fragments.append(indices)
                for c in indices:
                    w=((row//64*(cols//8)+c)*64+row%64)*8
                    assert w+8<=h*rows*cols and 8*c+8<=cols
            ref=reduce_tree(fragments)
            for m in range(3):
                s=[((fragments[l],fragments[l+128]),(fragments[l+64],fragments[l+192])) for l in range(64)]
                for d in (32,16):s=[(s[l],s[l^d]) for l in range(64)]
                assert s[:16]==ref
                for l in range(16):
                    tree=fragments[l::16]
                    for d in (8,4,2,1):tree=[(tree[i],tree[i+d]) for i in range(d)]
                    assert tree==[ref[l]]
                    for owner in (m*64+l,m*16+l):
                        assert owner%16==l and owner<256
            for l in range(16):assert sorted(sum(fragments[l::16],()))==list(range(cols//8))
        print('PASS',q,h,h*rows//16,'groups, tree/shuffle/rotation, all fragments')
