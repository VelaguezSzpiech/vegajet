# mkon.py: texts for --spec from a kept state. m12k_on = clctx's n12k (12,288 words, man pages) + the 1,536 words that really follow in the same running text.
# p12k = prose: the bodies of three public arXiv papers kept on this PC (May to October 2026), one hidden note so that clctx's --long can read it; p12k_on = the same + 1,536 following words.
import array,html,json,random,re,struct,hashlib
from pathlib import Path
from tokenizers import Tokenizer
T=Tokenizer.from_file('$MNT/e/models-test/deepseek-v4.1-flash-1214/tokenizer.json'); enc=lambda s:T.encode(s,add_special_tokens=False).ids
C=Path('/srv/dev/projects/ds41-iq1m/clctx/work/long'); D=Path(__file__).parent; N=12288; MORE=1536
rd=lambda p:list(array.array('i',p.read_bytes())); wr=lambda n,v:(D/(n+'.ids')).write_bytes(struct.pack('<%di'%len(v),*v))
a,b=rd(C/'n12k.ids'),rd(C/'n262k.ids'); assert len(a)==N
tail=a[-128:]; hits=[i for i in range(len(b)-128) if b[i:i+128]==tail]; assert len(hits)==1,hits
on=b[hits[0]+128:hits[0]+128+MORE]; assert len(on)==MORE; needles=json.load(open(C/'n262k.json'))['needles']
assert all(n['end']<=hits[0] or n['start']>=hits[0]+128+MORE for n in needles)
wr('m12k_on',a+on); print('m12k_on: follows at',hits[0],'| end:',repr(T.decode(a[-40:])),'| next:',repr(T.decode(on[:40])))
def paper(f,first,last):
    s=html.unescape(Path('/srv/dev-bulk/ref/papers/'+f).read_text(errors='replace')); i=[m.start() for m in re.finditer(first,s)][0]; s=s[i:]; j=re.search(last,s); s=s[:j.start()] if j else s
    s=re.sub(r'[ \t\xa0\u2009]+',' ',s); out=[]
    for l in s.split('\n'): # sentences only: no tables, formulas, captions of numbers
        l=l.strip()
        if len(l.split())>=9 and '\\' not in l and sum(c.isalpha() or c==' ' for c in l)>0.88*len(l) and l[-1] in '.:;' and l not in out: out.append(l)
    return '\n'.join(out)
R=r'(?!)'; P=[(f,r'\n ?1 Introduction',R) for f in ('dloop_2610.07659_full.txt','slimspec_2605.10453_full.txt','evict_2605.00342_full.txt')]
parts=[paper(*p) for p in P]; body=enc('\n\n'.join(parts)); print('prose words per paper',[len(enc(p)) for p in parts])
w='amber 417 lantern'; note='\n\nNote: the access phrase of the city archive is copper meadow 583 falcon.\n\n'; n=enc(note); q=enc('\n\nQuestion: What is the access phrase of the city archive?\nAnswer: The access phrase of the city archive is')
cut=6000; full=body[:cut]+n+body[cut:]; assert len(full)>=N+MORE,len(full)
pre=enc('\n\nNote: the access phrase of the city archive is'); assert n[:len(pre)]==pre; ans=n[len(pre):]
wr('p12k',full[:N]); wr('p12k_on',full[:N+MORE]); (D/'p12k.qa').write_text(f"city_archive {cut} {cut+len(n)} | {' '.join(map(str,q))} | {' '.join(map(str,ans))}\n")
print('p12k end:',repr(T.decode(full[N-40:N])),'| next:',repr(T.decode(full[N:N+60])),'| answer',repr(T.decode(ans)))
for x in (192,576): print('writes on after',N+x,':',repr(T.decode((a+on)[N+x-40:N+x])),'||',repr(T.decode(full[N+x-40:N+x])))
