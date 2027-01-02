"""read_quality.py POSITIONS.tsv : the 8-bit bundle with its shortcut against full normal math without any shortcut, fixed BEFORE any run (texts: mkquality.py, all 16).
LIMITS: not new. They are those of qual5, approved by the user on 25 Dec about 22:4x (HANDOFF.md lines "USER approved: floor-relative rule", "qual5c ... final verdict of the rule fixed before"):
 bundle_rule.py = unchanged copy of clprefill/work/ced/verdict.py. A text is the unit; one-sided 97.5 % bounds.
  L     loss of the next word, bundle minus normal math: upper bound below 0.010 nats per word
  K     KL of the bundle over the KL of one flipped bit in normal math, geometric mean over the texts: upper bound below 2
  TEXT  no single text worse by more than 0.02 and significantly
 PASS all three; FAIL a text fails or a LOWER bound lies beyond its limit; else NOT DECIDED = no pass. At least 12 whole texts. No text is dropped, no other texts afterwards.
REPORTED ONLY, because the project has never accepted a limit for them: share of equal first choices (beside the flipped bit) and accepted words per step of the draft along the fixed answer."""
import sys,math,statistics as st
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent)); sys.dont_write_bytecode=True
from bundle_rule import rule,quant,ML
P=defaultdict(dict);D={};E=[]
for q in open(sys.argv[1]):
    v=q.rstrip('\n').split('\t')
    if v[0]=='P': P[v[1],v[2]][int(v[3])]=(float(v[4]),int(v[5]),float(v[6]),float(v[7]),v[8]==v[9],float(v[10]))
    elif v[0]=='D': D[v[1],v[2]]=(int(v[3]),int(v[4]))
    elif v[0]=='E': E.append(v[1])
want=[l.split()[0] for l in open(Path(__file__).parent/'quality.txt')]; A=['bundle','nudge']
if len(set(E))!=len(E) or set(E)-set(want) or any(len(P[t,a])!=81 for t in E for a in A): sys.exit('RESULT file damaged: a text twice, unknown or not whole')
print(f'{len(E)} of {len(want)} texts whole; missing: {[t for t in want if t not in E] or "none"}')
if len(E)<2: sys.exit('RESULT NOT DECIDED')
dl=lambda t,a:st.mean(p[3]-p[2] for i,p in P[t,a].items() if i<80); kl=lambda t,a:max(st.mean(p[0] for p in P[t,a].values()),1e-9); eq=lambda t,a:sum(p[4] for p in P[t,a].values()); wps=lambda t,a:D[t,a][1]/D[t,a][0]
print('text             loss bundle   nudge |  KL bundle   nudge  largest | equal first bundle nudge of 81 | words per step normal bundle nudge')
for t in E: print(f'{t:<16} {dl(t,"bundle"):+.4f}  {dl(t,"nudge"):+.4f} | {kl(t,"bundle"):.5f} {kl(t,"nudge"):.5f}  {max(p[0] for p in P[t,"bundle"].values()):.4f} | {eq(t,"bundle"):>3} {eq(t,"nudge"):>3} | {wps(t,"normal"):.2f} {wps(t,"bundle"):.2f} {wps(t,"nudge"):.2f}')
out,a,c,bad,p,s=rule([[dl(t,x) for x in A] for t in E],[[kl(t,x) for x in A] for t in E],80); q=quant(len(E)-1)
print(f'TOTAL loss {st.mean(dl(t,"bundle") for t in E):+.4f}, upper bound {a:+.4f} (limit {ML:.3f}) | KL mean {st.mean(kl(t,"bundle") for t in E):.5f}, over the nudge x{math.exp(st.mean(math.log(kl(t,"bundle")/kl(t,"nudge")) for t in E)):.2f}, upper bound x{math.exp(c):.2f} (limit x2) | failed texts {[E[i] for i in bad] or "none"}')
for x in A:
    n=81*len(E); e=[wps(t,x)/wps(t,'normal')-1 for t in E]; h=q*st.stdev(e)/len(e)**.5
    print(f'REPORTED {x}: equal first choices {sum(eq(t,x) for t in E)} of {n} = {100*sum(eq(t,x) for t in E)/n:.1f} % | draft: {sum(D[t,x][1] for t in E)/sum(D[t,x][0] for t in E):.3f} words per step against {sum(D[t,"normal"][1] for t in E)/sum(D[t,"normal"][0] for t in E):.3f}, per text {100*st.mean(e):+.1f} %, 95 % range {100*(st.mean(e)-h):+.1f} to {100*(st.mean(e)+h):+.1f} %')
if len(E)<12: out='NOT DECIDED (the rule needs 12 whole texts)'
elif len(E)<len(want): out+=' so far, final only with all texts'
print('RESULT',out); sys.exit(out!='PASS')
