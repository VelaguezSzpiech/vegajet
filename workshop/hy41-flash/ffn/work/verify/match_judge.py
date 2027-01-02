#!/usr/bin/env python3
"""match_judge.py LOG [case ...]   Matching on texts the model wrote (engine line "case NAME: N tokens in, out: ..."); prompts from ffn/work/copy. Fixed before the texts exist:
match = end of the text of at least 5 tokens seen earlier, latest longest place; then K-1 drafts, else a plain step. No draft step. C = 7.64 / 11 / 14 / 17 ms, further rows + 3 ms (ESTIMATE). tok/s DERIVED."""
import re, sys, policy as p; from policy import *
C={1:7.64,**{k:11.+3*(k-2) for k in range(2,9)}}; F={'long':HERE+'ref/work/golden/long.i32','own':HERE+'synth/work/own140.i32'}
want=sys.argv[2:] or ['copyedit','toolloop']; seen=set()
for l in open(sys.argv[1],errors='replace'):
    m=re.match(r'\s*case (\w+): (\d+) tokens in, out: ([\d ]+)',l)
    if not m or m[1] not in want or m[1] in seen: continue
    n=m[1]; seen.add(n); P=int(m[2]); pr=np.fromfile(F.get(n,HERE+f'ffn/work/copy/{n}.i32'),dtype=np.int32)[:P]; assert len(pr)==P
    x=Text(); x.t=[int(v) for v in pr]+[int(v) for v in m[3].split()]; x.A=list(range(P-1,len(x.t)-8)); prep(x)
    print(f'\n{n}: {P} PROMPT, {len(x.t)-P} NEW tokens, {len(x.A)} places judged\n| match length | places | right in a row, of 7, mean | >=1 | >=3 | >=5 | >=7 |\n|---|---|---|---|---|---|---|')
    for lo,hi in ((1,4),(5,7),(8,15),(16,16)):
        s=[x.run[a] for a in x.A if lo<=x.m[a]<=hi]
        if s: print(f'| {lo}-{hi} | {len(s)} ({100*len(s)/len(x.A):.0f} %) | {np.mean(s):.1f} | '+' | '.join(f'{np.mean([r>=q for r in s]):.2f}' for q in (1,3,5,7))+' |')
    R={}
    for K in (2,3,4,6,8):
        t,ms,r,c=play([x],lambda x,a:('m',K-1) if x.m[a]>=5 else ('p',0),C,0); pl=c.get(('p',0),0); full=r-pl; R[K]=(t,pl,full)
        need=(4*t-7.64*pl)/full if full else 0
        print(f'{K} rows: {1e3*t/ms:.0f} tok/s, {t/r:.2f} tokens a round, {100*pl/r:.0f} % plain rounds; 250 tok/s needs C({K}) = {need:.1f} ms')
    t4,p4,f4=R[4]; per=(7.64*p4+C[4]*f4)/t4
    for K in (6,8):
        t,pl,full=R[K]
        if full: print(f'{K} rows beat 4 rows if C({K}) < {(per*t-7.64*pl)/full:.1f} ms (C(4) = {C[4]:.0f})')
print('missing:',[w for w in want if w not in seen])
