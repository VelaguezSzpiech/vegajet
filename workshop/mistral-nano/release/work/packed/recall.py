exec(open('../packed/prompts.py').read().split('paths=')[0])
a=json.loads((root/'private.json').read_text())
with (root/'recall.bin').open('wb') as f:
 for i,q in enumerate(a):
    old=ids(q)
    r=q.rsplit('natural prose',1)[0]+'natural prose. Correction: instead quote only the exact three words from the Archive verification phrase on the very first line.'
    new=ids(r)
    assert new[:249984]==old[:249984],i
    print(i,len(new),flush=True)
    array.array('i',[len(new)-249984,*new[249984:]]).tofile(f)
