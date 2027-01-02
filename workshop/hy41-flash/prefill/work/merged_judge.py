# merged_judge.py long|short READ.log REF.log   long: 1,000 and 1,900 tokens, short: 256 and 512 (no speed rule). The rule fixed before the run (coordinator, 12-26): switch + way 26 + switch at least 10 % faster than groups of 4 at 1,000 and at 1,900 tokens, all caches of the switched prompts bit-equal to the release engine with way 26, weights the same after every switch.
# short alone says nothing about decoding after a switch: its KEEP counts only if long has passed with the same build.
import os,re,sys
N={"long":(1000,1900),"short":(256,512)}[sys.argv[1]]; a,b=open(sys.argv[2]).read(),open(sys.argv[3]).read(); bad=[]
t={m[1]:float(m[2]) for m in re.finditer(r'MEASURED PROMPT entry 0 case (\S+): .*?, ([\d.]+) ms, first token',a)}
for n in N:
    g,s=t.get(f'gr-{n}'),t.get(f'sw-{n}')
    if not g or not s: bad.append(f'{n} tokens: a time is missing'); continue
    gain=100*(1-s/g); print(f'MEASURED {n} tokens: groups of 4 {g:.0f} ms, with both switches {s:.0f} ms, {gain:.1f} % less time'+('' if n>512 else ' (no rule here)'))
    if n>512 and gain<10: bad.append(f'{n} tokens: under 10 % less time')
H=lambda x,c:{(int(m[1]),int(m[2])):m[3] for m in re.finditer(r'HASH case '+c+r' card (\d) layer (\d+): (rows \w+ raw \w+ keys \w+)',x)}
for n in N:
    p,q=H(a,f'sw-{n}'),H(b,f'sw-{n}')
    if len(p)!=126 or len(q)!=126: bad.append(f'{n} tokens: {len(p)} and {len(q)} of 126 cache numbers'); continue
    d=[k for k in sorted(p) if p[k]!=q[k]]; print(f'caches after {n} tokens, 42 layers on 3 cards:','EQUAL to way 26' if not d else f'{len(d)} DIFFER, first card {d[0][0]} layer {d[0][1]}: {p[d[0]]} against {q[d[0]]}')
    if d: bad.append(f'{n} tokens: caches differ')
for c in range(3):
    w=re.findall(rf'HASH case \S+ card {c}: weights (\w+)',a)
    if len(w)!=(5 if 1000 in N else 4) or len(set(w))!=1: bad.append(f'card {c}: weights {w}')
    else: print(f'card {c}: weights equal after all switches, one part a layer')
for n in N:
    for k in ('gr','sw'):
        m=re.search(rf'PLAIN case {k}-{n}: (\d+) drafted tokens.*: (EQUAL|DIFFER)',a); t=re.search(rf'TEXT case {k}-{n}:(.*)',a); print(f'{k}-{n}: text{t[1] if t else " missing"} | drafts against plain decoding:',m[2] if m else 'missing')
        if not m or m[2]!='EQUAL' or int(m[1])<15: bad.append(f'{k}-{n}: drafted text is not the plain text')
for m in re.finditer(r'MEASURED SWITCH.*',a): print(m[0],'(repack-a, DERIVED for card 0: 185 and 142 ms)')
# decoding after the switches (review of lane ffn): the first text once more at the end of the long load, against its first reading, before any switch: caches, text and every best logit of prompt and new tokens
if 1000 in N:
    p,q=H(a,'gr-1000'),H(a,'gr-1000b'); w=lambda pat,c:(re.findall(pat.replace('@',c),a) or [None])[-1]
    same=[len(p)==126 and p==q]+[w(pat,'gr-1000') is not None and w(pat,'gr-1000')==w(pat,'gr-1000b') for pat in (r'TEXT case @:(.*)',r'BITS entry 0 case @: (\d+ best logits, hash \w+)')]
    print('gr-1000 before every switch against gr-1000b after four: caches %s, text %s, best logits of all positions %s'%tuple('EQUAL' if x else 'DIFFER' for x in same))
    if not all(same): bad.append('decoding after the switches is not the decoding before them')
for x in re.findall(r'^WEIGHTS .*',a,re.M): print(x)
# first token of every switched prompt against the prefill engine alone
for n in N:
    p=re.search(rf'MEASURED PROMPT entry 0 case sw-{n}: .* first token (\d+, value -?\d+\.\d{{4}})$',a,re.M); q=[x+', value '+y for x,y in re.findall(rf'^case sw-{n} chunk \d+ .*last_tok=(\d+) \((-?\d+\.\d{{4}})\)',b,re.M)]; print(f'sw-{n}: first token',p and p[1],'| prefill engine alone',q[-1] if q else None)
    if not p or len(q)!=(n+63)//64 or p[1]!=q[-1]: bad.append(f'{n} tokens: first token or its value differs or is missing')
    if not re.search(rf'^WEIGHTS case sw-{n}: all buffers as loaded, ',a,re.M): bad.append(f'{n} tokens: weights not compared after the switch back')
# how the runs ended: the engine's last check, and the last line of the card log for exactly this file
if not re.search(r'^address check: \d+ launches PASS$',a,re.M): bad.append('read: no address check at the end')
C=[l.rstrip('\n').split('\t') for l in open(os.environ.get('CARD_LOG','/srv/dev/projects/hy41-flash/CARD-LOG.tsv'),errors='replace')]
for f,name in ((sys.argv[2],'read'),(sys.argv[3],'ref')):
    r=[x for x in C if os.path.realpath(f) in map(os.path.realpath,x[4:])]; print(name,'ended with',r[-1][4] if r else 'no line in the card log')
    if not r or r[-1][4]!='rc=0': bad.append(name+': did not end with rc=0')
# remark, no rule: the second token of the text beside the one the prefill engine decodes after the prompt (other kernels, a near tie may flip)
for n in N:
    t=re.search(rf'TEXT case sw-{n}: \d+ (\d+)',a); q=re.search(rf'^case sw-{n} decode_after 0 .*argmax=(\d+)',b,re.M); print(f'REMARK sw-{n}: second token',t and t[1],'| prefill engine alone',q and q[1],'' if t and q and t[1]==q[1] else '| NOT EQUAL, look at the text')
# a run that computed nothing (stand-in: everything zero) must never pass
sw=re.findall(r'MEASURED SWITCH case sw-(\d+), clock of each card: to the order of the file ([\d.]+) ([\d.]+) ([\d.]+) ms, back ([\d.]+) ([\d.]+) ([\d.]+) ms',a)
if sorted(int(x[0]) for x in sw)!=list(N) or any(float(v)<=0 for x in sw for v in x[1:]): bad.append('switch times missing or zero')
for n in N:
    for x,name in ((a,'read'),(b,'ref')):
        d=len({v.split()[1] for v in H(x,f'sw-{n}').values()})
        if d<42: bad.append(f'{name}, {n} tokens: only {d} different numbers of cache rows in 42 layers, caches empty')
for x,name in ((a,'read'),(b,'ref')):
    if 'FATAL' in x: bad.append(name+': FATAL')
print('RULE '+('KEEP' if not bad else 'FAIL: '+'; '.join(bad))); sys.exit(bool(bad))
