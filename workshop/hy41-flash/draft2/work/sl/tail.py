# tail.py TL...   per timeline: ends of the groups, share of the launch after the median group has ended, work per tenth of the launch
import sys, collections
for f in sys.argv[1:]:
    st, en = {}, {}; mem = collections.Counter(); alu = collections.Counter(); rows = []
    for l in open(f):
        a = l.split(); g = int(a[0]); s, e = int(a[2]), int(a[3]); st[g] = min(st.get(g, s), s); en[g] = max(en.get(g, 0), e); rows.append((s, e-s))
    ends = sorted(en.values()); n = len(ends); T = ends[-1]; u = 1725.
    act = [sum(1 for g in en if st[g] <= T*(i+.5)/10 < en[g]) for i in range(10)]
    ins = collections.Counter(min(9, s*10//T) for s, _ in rows)
    print(f"{f.split('/')[-1]:14s} groups {n} starts {min(st.values())/u:.2f}-{max(st.values())/u:.2f}  ends first {ends[0]/u:.1f} 10% {ends[n//10]/u:.1f} median {ends[n//2]/u:.1f} 90% {ends[n*9//10]/u:.1f} last {T/u:.1f} | mean life/launch {sum(en[g]-st[g] for g in en)/n/T:.2f}")
    print('    groups alive per tenth', act, ' traced instructions per tenth', [ins[i] for i in range(10)])
