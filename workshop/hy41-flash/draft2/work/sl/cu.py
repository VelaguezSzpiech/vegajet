# cu.py TL...   end of the last group on each compute unit (12 groups each, place = group modulo 64 as the simulator deals them), and how unevenly the units finish
import sys, collections
for f in sys.argv[1:]:
    en=collections.defaultdict(int)
    for l in open(f):
        a=l.split(); g=int(a[0]); en[g]=max(en[g],int(a[3]))
    cu=collections.defaultdict(int)
    for g,e in en.items(): cu[g%64]=max(cu[g%64],e)
    v=sorted(x/1725 for x in cu.values()); print(f"{f.split('/')[-1]:12s} units end first {v[0]:.1f} mean {sum(v)/64:.1f} last {v[-1]:.1f}: idle at the end {v[-1]-sum(v)/64:.2f} us a launch")
