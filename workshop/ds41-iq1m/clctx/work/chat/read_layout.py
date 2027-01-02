# read_layout.py LOG : reads a run of layout.sh (chat3). The rule and the verdict are the program's (tools/iq_chat_layout.hpp, fixed before the run); here the bad rows are listed.
import re,sys
t=open(sys.argv[1],errors='replace').read(); ways=('one word','three words','tiles, normal math','tiles, 8-bit bundle')
rows={(a,w):[float(x) for x in v.split()] for a,w,v in re.findall(r'LAYOUT ROWS (\w+) (one word|three words|tiles, normal math|tiles, 8-bit bundle) ([\d.e+\- naif]+)',t)}
words={a:[x.split(':') for x in v.split()] for a,v in re.findall(r'LAYOUT WORDS (\w+) last rows word:length of layer 39 (.*)',t)}
for l in re.findall(r'MEASURED LAYOUT .*',t): print(l[:420])
for a in words:
    if (a,ways[0]) not in rows: continue
    z=lambda w:rows.get((a,w),[]); mid=sorted(float(x[1]) for x in words[a])[len(words[a])//2]
    print(f'\n{a}: rows over 0.3 in any normal way (row, word, length against the median, one, three, tiles normal, bundle)')
    for i,(w,n) in enumerate(words[a]):
        v=[z(k)[i] if z(k) else float('nan') for k in ways]
        if max(v[:3])>.3: print(f'  {i:3} {w:>7} {float(n)/mid:5.2f} '+' '.join(f'{x:6.3f}' for x in v))
    top=lambda w:set(sorted(range(len(z(w))),key=lambda i:-z(w)[i])[:10]); print('  of the 10 worst rows shared with "one word":',{k:len(top(ways[0])&top(k)) for k in ways[1:] if z(k)})
v=re.search(r'LAYOUT VERDICT (\w[\w ]*):',t); ok=bool(v and v[1]=='ORDINARY' and 'prefill comparison PASS' in t); print('\nRESULT',v[1] if v else 'NO VERDICT','PASS' if ok else 'NOT PASSED'); sys.exit(not ok)
