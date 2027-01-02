# Break-even length of a prompt: decode engine in groups of 4 rows against switch + prefill steps of 64 + switch. MEASURED inputs, DERIVED result.
import re
L='cards/v20-ends-a.log'; full={}; part=[]
for l in open(L,errors='replace'):
    m=re.match(r'case end(\d+)-same8 chunk (\d+) \(pos (\d+)\.\.\d+, real (\d+)\): gpu ([\d.]+)',l)
    if m:
        if m[1]=='0': full[int(m[2])]=float(m[5])/1e3
        elif m[4]!='64': part.append(float(m[5])/1e3-full[1])
COLD=43.0                       # ms, first step: wall minus card time in the same log (table rows of the first 64 tokens not there yet)
extra=sum(part)/len(part)       # a step that is not full takes longer than a full one at the same place
def prefill(n,f): s=(n+63)//64; return COLD+f*(sum(full[min(i,29)] for i in range(s))+(extra if n%64 else 0))
ROW1,ROW4=6.728,12.3/4
def limit(per,f,sw=327.0,cold=True):
    wins=[n for n in range(1,1900) if sw+prefill(n,f)-(0 if cold else COLD)<per*n]; bad=[n for n in range(1,1900) if n not in set(wins)]; return wins[0],max(bad)+1
print('part step + %.1f ms'%extra)
WAYS=(('v20 same8 2289',1.0),('way 20 2215',436.8/451.4),('way 30 2177',2177/2289.4),('way 26 2131',2131/2289.4))      # us a token steady over 1920, MEASURED; scaled over all steps alike, DERIVED
for name,per in (('groups of 4, 3.075 ms',ROW4),):
    for v,f in WAYS: print(name,'|',v,'| first n that wins, from here on always:',limit(per,f),'| without the cold 43 ms:',limit(per,f,cold=False))
for n in (256,512,1000,1900):
    print(n,'tokens: groups of 4 %.0f ms'%(ROW4*n),*('| %s: %.0f ms, %.1f %% less time'%(v,327+prefill(n,f),100*(1-(327+prefill(n,f))/(ROW4*n))) for v,f in WAYS))

# way 29: 128 rows, 1932 us a token steady (MEASURED); a prompt is filled up to 128, a step costs two of today's (DERIVED)
def p128(n): f=1932/2289.4; s=(n+127)//128; return COLD*2+f*sum(full[min(2*i+j,29)] for i in range(s) for j in (0,1))+(extra if n%128 else 0)      # cold start doubled: twice the table rows (ESTIMATE)
w=[n for n in range(1,1900) if 327+p128(n)<ROW4*n]; bad=[n for n in range(1,1900) if n not in set(w)]; print('way 29, 128 rows: first n that wins',w[0],', always from',max(bad)+1)
for n in (512,1000,1900): print(n,'tokens: groups of 4 %.0f ms, way 29 %.0f ms, %.1f %% less time'%(ROW4*n,327+p128(n),100*(1-(327+p128(n))/(ROW4*n))))
