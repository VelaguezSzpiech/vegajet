# merged_judge_test.py   merged_judge.py on made-up logs: one good pair must be KEEP, every single fault must be FAIL and name itself
import subprocess,tempfile,os
J=os.path.join(os.path.dirname(os.path.abspath(__file__)),'merged_judge.py')
def logs():
    a=[];b=[]
    for n,g,s in ((1000,3075.,2517.),(1900,5842.,4466.)):
        for k,t in (('gr',g),('sw',s)):
            if k=='sw': a.append(f'MEASURED SWITCH case sw-{n}, clock of each card: to the order of the file 185.0 184.0 183.0 ms, back 142.0 141.0 140.0 ms')
            a.append(f'MEASURED PROMPT entry 0 case {k}-{n}: {n} tokens in some way, {t:.1f} ms, first token 5, value 1.0000')
            if k=='sw': a.append(f'WEIGHTS case sw-{n}: all buffers as loaded, 22.98 GiB on card 0, 61.0 ms')
            for c in range(3):
                for l in range(42): a.append(f'HASH case {k}-{n} card {c} layer {l}: rows {k=="gr":01x}{n:08x}{l:02x} raw 00{l:02x} keys 0{c}{l:02x}')
                a.append(f'HASH case {k}-{n} card {c}: weights ab{c}')
            a.append(f'PLAIN case {k}-{n}: 15 drafted tokens and their values against decoding one at a time from the same caches: EQUAL'); a.append(f'TEXT case {k}-{n}: 5 6 7')
        b+=[x for x in a if x.startswith(f'HASH case sw-{n}') and 'layer' in x]+[f'case sw-{n} chunk {i} (pos {i*64}..{i*64+63}, real 64): gpu 1.0 us, last_tok={5 if i==(n-1)//64 else 9} (1.0000), status=0' for i in range((n+63)//64)]
    a.append('BITS entry 0 case gr-1000: 3045 best logits, hash 00aa'); a+=[x.replace('gr-1000:','gr-1000b:').replace('gr-1000 ','gr-1000b ') for x in a if 'gr-1000:' in x or 'gr-1000 ' in x]; a.append('address check: 20469 launches PASS')
    return a,b
def run(a,b,rc=('rc=0','rc=0')):
    with tempfile.TemporaryDirectory() as d:
        for n,x in (('a',a),('b',b)): open(f'{d}/{n}','w').write('\n'.join(x)+'\n')
        open(f'{d}/c','w').write(''.join(f'12-26 1:0:0\tprefill\tx\tcards=0,1,2\t{q}\tabc\theat\t{d}/{n}\tsec=9\n' for n,q in zip('ab',rc) if q))
        r=subprocess.run(['python3','-I',J,'long',f'{d}/a',f'{d}/b'],capture_output=True,text=True,env={**os.environ,'CARD_LOG':f'{d}/c'}); return r.returncode,(r.stdout+r.stderr).strip().split('\n')[-1]
bad=0
def t(name,want,f,rc=('rc=0','rc=0')):
    global bad; a,b=logs(); a,b=f(a,b); r,l=run(a,b,rc); ok=(r==0)==(want=='KEEP') and want in l; bad+=not ok; print('ok  ' if ok else 'WRONG',name,'->',l[:150])
sub=lambda x,p,q:[y.replace(p,q) for y in x]
t('good','KEEP',lambda a,b:(a,b))
t('9.9 % at 1,000','1000 tokens: under 10 %',lambda a,b:(sub(a,'2517.0','2771.0'),b))
t('slower at 1,900','1900 tokens: under 10 %',lambda a,b:(sub(a,'4466.0','5900.0'),b))
t('one cache number','1900 tokens: caches differ',lambda a,b:(a,[y.replace('raw 0020','raw 0021') if 'sw-1900 card 2 layer 32:' in y else y for y in b]))
t('a cache line missing','125 of 126',lambda a,b:(a,[y for y in b if 'sw-1900 card 2 layer 41:' not in y]))
t('weights after a switch','card 1: weights',lambda a,b:([y.replace('ab1','ab9') if 'sw-1900 card 1: w' in y else y for y in a],b))
t('drafted text','sw-1000: drafted',lambda a,b:([y.replace('EQUAL','DIFFER') if 'PLAIN case sw-1000' in y else y for y in a],b))
t('stopped program','read: FATAL',lambda a,b:(a+['FATAL: x'],b))
t('no switch time','switch times missing or zero',lambda a,b:([y for y in a if 'SWITCH case sw-1900' not in y],b))
t('switch time zero','switch times missing or zero',lambda a,b:(sub(a,'142.0','0.0'),b))
t('caches of zeros','caches empty',lambda a,b:tuple([__import__('re').sub(r'rows \w+','rows 00',y) for y in x] for x in (a,b)))
only=lambda x,k,p,q:[y.replace(p,q) if k in y else y for y in x]
t('caches after the switches (ffn)','not the decoding before',lambda a,b:(only(a,'HASH case gr-1000b card 0 layer 7:','keys 0','keys 1'),b))
t('text after the switches (ffn)','not the decoding before',lambda a,b:(only(a,'TEXT case gr-1000b','5 6 7','5 6 8'),b))
t('logits after the switches (ffn)','not the decoding before',lambda a,b:(only(a,'BITS entry 0 case gr-1000b','00aa','00ab'),b))
t('last case missing (ffn)','not the decoding before',lambda a,b:([y for y in a if 'gr-1000b' not in y],b))
t('another first token (ffn)','1900 tokens: first token',lambda a,b:(only(a,'PROMPT entry 0 case sw-1900','token 5','token 6'),b))
t('another value of the first token','1000 tokens: first token',lambda a,b:(only(a,'PROMPT entry 0 case sw-1000','value 1.0000','value 1.0001'),b))
t('weights not compared','1900 tokens: weights not compared',lambda a,b:([y for y in a if 'WEIGHTS case sw-1900' not in y],b))
t('no address check (ffn)','no address check',lambda a,b:(a[:-1],b))
t('ended by the time limit (ffn)','read: did not end with rc=0',lambda a,b:(a,b),('rc=124','rc=0'))
t('ref without card line','ref: did not end with rc=0',lambda a,b:(a,b),('rc=0',None))
t('a time missing','a time is missing',lambda a,b:([y for y in a if 'PROMPT entry 0 case gr-1000' not in y],b))
print('JUDGE TEST','WRONG' if bad else 'PASS')
