# Memory and transfer budget of DeepSeek-V4.1-Flash-1214 GSQ-RCO IQ1_M on 3x MI50. All results are DERIVED, none measured.
import re,collections,sys
B={'IQ1_S':1.5625,'IQ1_M':1.75,'IQ2_XXS':2.0625,'IQ2_XS':2.3125,'IQ2_S':2.5625}
L=collections.defaultdict(dict)
for l in open(sys.argv[1]):
    m=re.match(r'blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight: (\S+)',l)
    if m: L[int(m[1])][m[2]]=m[3]
W=2304*5120; G=2**30
ex={i:sum(B[t]*W/8 for t in L[i].values()) for i in L}
assert len(ex)==40 and all(len(v)==3 for v in L.values())
exp=sum(ex.values())*384; tot=121.04e9
print('layer patterns',collections.Counter((v['gate'],v['up'],v['down']) for v in L.values()))
print(f'expert MB min {min(ex.values())/1e6:.2f} max {max(ex.values())/1e6:.2f} mean {exp/15360/1e6:.2f}')
print(f'experts {exp/G:.1f} GiB, dense rest {(tot-exp)/G:.1f} GiB, expert bytes per token {sum(ex.values())*6/1e6:.0f} MB')
x=sum(ex.values())*6
for v in (70,72,74,76,78,80,82):
    f=min(1,v*G/exp); print(f'experts in VRAM {v} GiB = {f:.0%}, RAM {(exp/G-v):.1f} GiB;',
      ' '.join(f'miss {m:.0%}: {x*m/1e6:.0f} MB = {x*m/35.29e9*1e3:.1f} ms' for m in (1-f,(1-f)/2,(1-f)/4)))
