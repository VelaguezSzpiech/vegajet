import re,glob
U=176128; same=0; n=0
for f in sorted(glob.glob('/srv/dev/projects/ds41-iq1m/*/work/cards/*.log')):
    t=open(f,errors='replace').read()
    if 'SPEC-MEMORY' not in t or 'readings of the words behind' not in t: continue
    base=None; op=0; have=None; first=None
    for l in t.split('\n'):
        m=re.match(r'MEASURED SPEC-MEMORY (\S+) card 0: used (\d+)',l)
        if m:
            w,u=m[1],int(m[2])
            if w=='draft-loaded': base=u; continue
            if ':' in w and not w.startswith('begun'):
                if first is None: first=u; base=u; op=0  # behind the first pass
                else: op+=1
                continue
            if ':' not in w and w!='lowest' and first is not None:
                g=u-base; n+=1; ok=round(g/U)==op; same+=ok; print(f"{f.split('/')[-1]:18} {w}: texts opened behind the first pass {op}, growth {g} = {g/U:.2f} units {'=' if ok else 'OTHER'}"); base=u; op=0; have=None
            continue
        if re.match(r'MEASURED SPEC-SLOTBITS',l): op+=2
        elif re.match(r'MEASURED SPEC-SLOTTIE',l): op+=2
        elif (m:=re.match(r'MEASURED SPEC-TIE \S+ \S+ token (\d+)',l)) and 'same steps as an earlier' not in l and m[1]!='0':
            op+=1+(2 if have!=m[1] else 0); have=m[1]
print(same,'of',n,'places match')
