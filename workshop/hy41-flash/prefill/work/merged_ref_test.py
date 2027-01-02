# merged_ref_test.py REF.log   the judge's reading of a REAL ref log: a read log is made from its numbers (long and short), must be KEEP; then one number of the ref log changed in the copy must be FAIL. The real log is only read.
import re,subprocess,sys,tempfile,os
W=os.path.dirname(os.path.abspath(__file__)); real=open(sys.argv[1]).read(); wrong=0
def read(N):
    a=[]
    for n in N:
        h=re.findall(rf'^HASH case sw-{n} card \d layer .*$',real,re.M); f=re.findall(rf'^case sw-{n} chunk \d+ .*last_tok=(\d+) ',real,re.M)[-1]; v=re.findall(rf'^case sw-{n} chunk \d+ .*last_tok=\d+ \(([^)]*)\)',real,re.M)[-1]; s=re.search(rf'case sw-{n} decode_after 0 .*argmax=(\d+)',real)[1]
        for k,t in (('gr',9000.),('sw',4000.)):
            a+=[f'MEASURED PROMPT entry 0 case {k}-{n}: {n} tokens in some way, {t} ms, first token {f}, value {v}']+([f'WEIGHTS case sw-{n}: all buffers as loaded, 23 GiB on card 0, 61.0 ms'] if k=='sw' else [])+[x.replace('sw-',k+'-') for x in h]+[f'HASH case {k}-{n} card {c}: weights ab{c}' for c in range(3)]
            a+=[f'PLAIN case {k}-{n}: 15 drafted tokens and their values against decoding one at a time from the same caches: EQUAL',f'TEXT case {k}-{n}: {f} {s} 7',f'BITS entry 0 case {k}-{n}: 45 best logits, hash 00aa']
        a.append(f'MEASURED SWITCH case sw-{n}, clock of each card: to the order of the file 185.0 184.0 183.0 ms, back 142.0 141.0 140.0 ms')
    if 1000 in N: a+=[re.sub(r'gr-1000(?=[: ])','gr-1000b',x) for x in a if re.search(r'gr-1000[: ]',x)]
    return a+['address check: 20469 launches PASS']
def judge(kind,a,ref):
    with tempfile.TemporaryDirectory() as d:
        open(d+'/a','w').write('\n'.join(a)+'\n'); open(d+'/b','w').write(ref); open(d+'/c','w').write(''.join(f'x\tprefill\tx\tc\trc=0\ty\tz\t{d}/{n}\n' for n in 'ab'))
        r=subprocess.run(['python3','-I',W+'/merged_judge.py',kind,d+'/a',d+'/b'],capture_output=True,text=True,env={**os.environ,'CARD_LOG':d+'/c'}); return r.returncode,r.stdout.strip().split('\n')
for kind,N in (('long',(1000,1900)),('short',(256,512))):
    rc,o=judge(kind,read(N),real); wrong+=rc!=0; print(kind,'rc',rc); print(*['  '+x[:170] for x in o if x.startswith(('caches','sw-','REMARK','RULE')) and ': text' not in x],sep='\n')
    n=N[1]; x=re.search(rf'HASH case sw-{n} card 2 layer 40: .*',real)[0]; rc,o=judge(kind,read(N),real.replace(x,x[:-1]+('0' if x[-1]!='0' else '1'))); wrong+=rc==0; print('  one number changed in a copy:',o[-1][:120])
    x=re.findall(rf'^case sw-{n} chunk \d+ .*$',real,re.M)[-1]; rc,o=judge(kind,read(N),real.replace(x,re.sub(r'last_tok=\d+','last_tok=3',x))); wrong+=rc==0; print('  another first token in a copy:',o[-1][:120])
print('REAL REF LOG','WRONG' if wrong else 'PASS')
